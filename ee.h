#ifndef EE_H
#define EE_H

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#ifndef EE_MAX_TREE_COMPLEXITY
#define EE_MAX_TREE_COMPLEXITY 32
#endif

#ifndef EE_MAX_SUBTREE_COMPLEXITY
#define EE_MAX_SUBTREE_COMPLEXITY 4
#endif

#ifndef EE_RAND_MAX
#define EE_RAND_MAX 0x7fffffff
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  EEInstrKindConst = 0,
  EEInstrKindParam,
  EEInstrKindAdd,
  EEInstrKindSub,
  EEInstrKindMul,
  EEInstrKindDiv,
  EEInstrKindMod,
  EEInstrKindLerp,
  EEInstrKindNeg,
  EEInstrKindSin,
  EEInstrKindCos,
  EEInstrKindsCount,
} EEInstrKind;

typedef struct {
  EEInstrKind    kind;
  union {
    float        constant;
    unsigned int param;
  } as;
} EEInstr;

typedef struct {
  EEInstr      *items;
  unsigned int  len, cap;
} EEProgram;

typedef struct {
  float *input;
  float  output;
} EETrainingEntry;

EEProgram ee_train(unsigned long long int seed,
                   unsigned int params_count,
                   unsigned int generations_count,
                   unsigned int generation_size,
                   unsigned int survivors_count,
                   EETrainingEntry *training_data,
                   unsigned int training_data_len);
float     ee_eval(EEProgram *program, float *input);
void      ee_print(FILE *stream, EEProgram *program);
void      ee_destroy(EEProgram *program);

#ifdef __cplusplus
}
#endif

#endif // EE_H

#ifdef EE_IMPLEMENTATION

static unsigned long long int ee_random_seed = 0;

// Stolen from https://github.com/kraj/musl/blob/kraj/master/src/prng/rand.c
static unsigned long long int ee_random() {
  ee_random_seed = 6364136223846793005ULL * ee_random_seed + 1;
  return ee_random_seed >> 33;
}

static void ee_program_init(EEProgram *program,
                            unsigned int params_count,
                            unsigned int index,
                            unsigned int limit) {
  unsigned int amount = 1;

  for (unsigned int i = 0; i < amount; ++i) {
redo:
    EEInstr instr;
    instr.kind = ee_random() % EEInstrKindsCount;

    switch (instr.kind) {
    case EEInstrKindConst: {
      instr.as.constant = (float) ee_random() / EE_RAND_MAX * 2.0 - 1.0;
    } break;

    case EEInstrKindParam: {
      if (params_count == 0)
        goto redo;
      instr.as.param = ee_random() % params_count;
    } break;

    case EEInstrKindAdd:
    case EEInstrKindSub:
    case EEInstrKindMul:
    case EEInstrKindDiv:
    case EEInstrKindMod: {
      if (amount >= limit)
        goto redo;
      amount += 2;
    } break;

    case EEInstrKindLerp: {
      if (amount >= limit)
        goto redo;
      amount += 3;
    } break;

    case EEInstrKindNeg:
    case EEInstrKindSin:
    case EEInstrKindCos: {
      if (amount >= limit)
        goto redo;
      ++amount;
    } break;

    case EEInstrKindsCount: break;
    }

    if (program->cap <= program->len) {
      if (program->cap == 0)
        program->cap = 16;
      else
        while (program->cap <= program->len)
          program->cap *= 2;
      program->items =
        realloc(program->items, program->cap * sizeof(*program->items));
    }
    memmove(program->items + index + 1, program->items + index,
            (program->len - index) * sizeof(*program->items));
    program->items[index] = instr;
    ++program->len;
  }
}

static float ee_lerp(float a, float b, float t) {
  return a + (b - a) * t;
}

static int ee_partition(EEProgram *programs,
                        float *results,
                        int low, int high) {
  float pivot = results[high];
  int i = low;

  for (int j = low; j < high; ++j) {
    if (results[j] < pivot) {
      EEProgram temp0 = programs[i];
      programs[i] = programs[j];
      programs[j] = temp0;
      float temp1 = results[i];
      results[i] = results[j];
      results[j] = temp1;
      ++i;
    }
  }

  EEProgram temp0 = programs[i];
  programs[i] = programs[high];
  programs[high] = temp0;
  float temp1 = results[i];
  results[i] = results[high];
  results[high] = temp1;

  return i;
}

static void ee_qsort(EEProgram *programs,
                     float *results,
                     int low, int high) {
  if (low >= high || low < 0)
    return;

  int pivot = ee_partition(programs, results, low, high);

  ee_qsort(programs, results, low, pivot - 1);
  ee_qsort(programs, results, pivot + 1, high);
}

// TODO: take expression depth into a count
static float ee_loss(float result, float expected, unsigned int program_len) {
  return fabs(result - expected) + program_len * 0.025;
}

static EEProgram ee_dup(EEProgram *program) {
  EEProgram result;
  result.len = program->len;
  result.cap = result.len;
  result.items = malloc(result.cap * sizeof(*result.items));
  memcpy(result.items, program->items, result.len * sizeof(*result.items));
  return result;
}

static void ee_remove(EEProgram *program, unsigned int *index) {
  unsigned int amount = 1;

  for (unsigned int i = 0; i < amount; ++i) {
    EEInstr *instr = program->items + *index;

    switch (instr->kind) {
    case EEInstrKindConst: break;
    case EEInstrKindParam: break;

    case EEInstrKindAdd:
    case EEInstrKindSub:
    case EEInstrKindMul:
    case EEInstrKindDiv:
    case EEInstrKindMod: {
      amount += 2;
    } break;

    case EEInstrKindLerp: {
      amount += 3;
    } break;

    case EEInstrKindNeg:
    case EEInstrKindSin:
    case EEInstrKindCos: {
      ++amount;
    } break;

    case EEInstrKindsCount: break;
    }

    --program->len;
    memmove(program->items + *index,
            program->items + *index + 1,
            (program->len - *index) * sizeof(*program->items));
    --*index;
  }
}

static EEProgram ee_mutate(EEProgram *program, unsigned int params_count) {
  EEProgram result = ee_dup(program);
  unsigned int index = ee_random() % result.len;
  ee_remove(&result, &index);
  ++index;
  ee_program_init(&result, params_count, index, EE_MAX_SUBTREE_COMPLEXITY);

  return result;
}

EEProgram ee_train(unsigned long long int seed,
                   unsigned int params_count,
                   unsigned int generations_count,
                   unsigned int generation_size,
                   unsigned int survivors_count,
                   EETrainingEntry *training_data,
                   unsigned int training_data_len) {
  ee_random_seed = seed;

  float *results = malloc(generation_size * sizeof(*results));
  EEProgram *gen0 = malloc(generation_size * sizeof(*gen0));
  memset(gen0, 0, generation_size * sizeof(*gen0));
  EEProgram *gen1 = malloc(generation_size * sizeof(*gen1));
  memset(gen1, 0, generation_size * sizeof(*gen1));

  for (unsigned int i = 0; i < generation_size; ++i)
    ee_program_init(gen0 + i, params_count, 0, EE_MAX_TREE_COMPLEXITY);

  for (unsigned int i = 1; i <= generations_count; ++i) {
    memset(results, 0, generation_size * sizeof(*results));

    for (unsigned int j = 0; j < generation_size; ++j) {
      for (unsigned int k = 0; k < training_data_len; ++k)
        results[j] += ee_loss(ee_eval(gen0 + j, training_data[k].input),
                              training_data[k].output,
                              gen0[j].len);
      results[j] /= training_data_len;
    }

    ee_qsort(gen0, results, 0, generation_size - 1);

    if (i > 1)
      for (unsigned int j = 0; j < generation_size; ++j)
        ee_destroy(gen1 + j);

    if (i == generations_count)
      break;

    for (unsigned int j = 0; j < survivors_count; ++j) {
      gen1[j * generation_size / survivors_count] =
        ee_dup(gen0 + j);
      for (unsigned int k = 1; k < generation_size / survivors_count; ++k)
        gen1[j * generation_size / survivors_count + k] =
          ee_mutate(gen0 + j, params_count);
    }

    EEProgram *temp = gen0;
    gen0 = gen1;
    gen1 = temp;
  }

  EEProgram result = gen0[0];

  for (unsigned int i = 1; i < generation_size; ++i)
    ee_destroy(gen0 + i);

  free(results);
  free(gen0);
  free(gen1);

  return result;
}

float ee_eval(EEProgram *program, float *input) {
  float stack[1024];
  unsigned int stack_len = 0;

  for (unsigned int i = 0; i < program->len; ++i) {
    EEInstr *instr = program->items + i;

    switch (instr->kind) {
    case EEInstrKindConst: {
      stack[stack_len++] = instr->as.constant;
    } break;

    case EEInstrKindParam: {
      stack[stack_len++] = input[instr->as.param];
    } break;

    case EEInstrKindAdd: {
      --stack_len;
      stack[stack_len - 1] = stack[stack_len] + stack[stack_len - 1];
    } break;

    case EEInstrKindSub: {
      --stack_len;
      stack[stack_len - 1] = stack[stack_len] - stack[stack_len - 1];
    } break;

    case EEInstrKindMul: {
      --stack_len;
      stack[stack_len - 1] = stack[stack_len] * stack[stack_len - 1];
    } break;

    case EEInstrKindDiv: {
      --stack_len;
      if (stack[stack_len - 1] == 0.0)
        stack[stack_len - 1] = 0.0;
      else
        stack[stack_len - 1] = stack[stack_len] / stack[stack_len - 1];
    } break;

    case EEInstrKindMod: {
      --stack_len;
      if (stack[stack_len - 1] == 0.0)
        stack[stack_len - 1] = 0.0;
      else
        stack[stack_len - 1] = fmodf(stack[stack_len], stack[stack_len - 1]);
    } break;

    case EEInstrKindLerp: {
      stack_len -= 2;
      stack[stack_len - 1] = ee_lerp(stack[stack_len + 1],
                                     stack[stack_len],
                                     stack[stack_len - 1]);
    } break;

    case EEInstrKindNeg: {
      stack[stack_len - 1] = -stack[stack_len - 1];
    } break;

    case EEInstrKindSin: {
      stack[stack_len - 1] = sinf(stack[stack_len - 1]);
    } break;

    case EEInstrKindCos: {
      stack[stack_len - 1] = cosf(stack[stack_len - 1]);
    } break;

    case EEInstrKindsCount: break;
    }
  }

  return stack[0];
}

static void _ee_print(FILE *stream, EEProgram *program, unsigned int *index) {
  EEInstr *instr = program->items + *index;

  switch (instr->kind) {
  case EEInstrKindConst: {
    fprintf(stream, "%f", instr->as.constant);
  } break;

  case EEInstrKindParam: {
    fprintf(stream, "$%u", instr->as.param);
  } break;

  case EEInstrKindAdd: {
    fputs("(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs("+", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindSub: {
    fputs("(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs("-", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindMul: {
    fputs("(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs("*", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindDiv: {
    fputs("(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs("/", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindMod: {
    fputs("(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs("%", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindLerp: {
    fputs("lerp(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(",", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(",", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindNeg: {
    fputs("-(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindSin: {
    fputs("sin(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindCos: {
    fputs("cos(", stream);
    --*index;
    _ee_print(stream, program, index);
    fputs(")", stream);
  } break;

  case EEInstrKindsCount: break;
  }
}

void ee_print(FILE *stream, EEProgram *program) {
  if (program->len > 0) {
    unsigned int index = program->len - 1;
    _ee_print(stream, program, &index);
  }
}

void ee_destroy(EEProgram *program) {
  free(program->items);
}

#endif // EE_IMPLEMENTATION
