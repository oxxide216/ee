#include <time.h>
#include <ctype.h>

#define EE_IMPLEMENTATION
#include "ee.h"

#define DEFAULT_EXPR "$0+$1"

static EETrainingEntry training_data[64];

static void parser_error(char *input, char *input_start) {
  fprintf(stderr, "%u: Syntax error\n",
          (unsigned int) (size_t) (input - input_start) + 1);
  exit(1);
}

static void parse_expr(EEProgram *program, char *start,
                       char **input, unsigned int *params_count);

static void parse_primary(EEProgram *program, char *start,
                          char **input, unsigned int *params_count) {
  char op = input[0][0];
  if (op == '-') {
    ++*input;
    parse_primary(program, start, input, params_count);
    program->items[program->len++] = (EEInstr) {
      EEInstrKindNeg,
      {},
    };
  } else if (op == '(') {
    ++*input;
    parse_expr(program, start, input, params_count);
    if ((*input)[0] != ')')
      parser_error(*input, start);
    ++*input;
  } else if (op == '$') {
    ++*input;
    char *end;
    unsigned int index = strtoul(*input, &end, 10);
    if (end == *input)
      parser_error(*input, start);
    *input = end;
    if (*params_count < index + 1)
      *params_count = index + 1;
    program->items[program->len++] = (EEInstr) {
      EEInstrKindParam,
      { .param = index },
    };
  } else if (isalpha(op)) {
    unsigned int len = 1;
    while (isalpha(input[0][len]))
      ++len;

    if (len == 4 && strncmp(*input, "lerp", len) == 0) {
      *input += len;
      if (input[0][0] != '(')
        parser_error(*input, start);
      ++*input;
      parse_expr(program, start, input, params_count);
      if (input[0][0] != ',')
        parser_error(*input, start);
      ++*input;
      parse_expr(program, start, input, params_count);
      if (input[0][0] != ',')
        parser_error(*input, start);
      ++*input;
      parse_expr(program, start, input, params_count);
      if (input[0][0] != ')')
        parser_error(*input, start);
      ++*input;
      program->items[program->len++] = (EEInstr) {
        EEInstrKindLerp,
        {},
      };
    } else if (len == 3 && strncmp(*input, "sin", len) == 0) {
      *input += len;
      if (input[0][0] != '(')
        parser_error(*input, start);
      ++*input;
      parse_expr(program, start, input, params_count);
      if (input[0][0] != ')')
        parser_error(*input, start);
      ++*input;
      program->items[program->len++] = (EEInstr) {
        EEInstrKindSin,
        {},
      };
    } else if (len == 3 && strncmp(*input, "cos", len) == 0) {
      *input += len;
      if (input[0][0] != '(')
        parser_error(*input, start);
      ++*input;
      parse_expr(program, start, input, params_count);
      if (input[0][0] != ')')
        parser_error(*input, start);
      ++*input;
      program->items[program->len++] = (EEInstr) {
        EEInstrKindCos,
        {},
      };
    } else {
      parser_error(*input, start);
    }
  } else if (isdigit(op)) {
    char *end;
    float number = strtof(*input, &end);
    if (end == *input)
      parser_error(*input, start);
    *input = end;
    program->items[program->len++] = (EEInstr) {
      EEInstrKindConst,
      { .constant = number },
    };
  } else {
    parser_error(*input, start);
  }
}

static void parse_mul_div_rem(EEProgram *program, char *start,
                          char **input, unsigned int *params_count) {
  parse_primary(program, start, input, params_count);
  while (input[0][0] == '*' || input[0][0] == '/' || input[0][0] == '%') {
    char op = input[0][0];
    ++*input;
    parse_primary(program, start, input, params_count);
    program->items[program->len++] = (EEInstr) {
      op == '*' ? EEInstrKindMul : op == '/' ? EEInstrKindDiv : EEInstrKindMod,
      {},
    };
  }
}

static void parse_add_sub(EEProgram *program, char *start,
                          char **input, unsigned int *params_count) {
  parse_mul_div_rem(program, start, input, params_count);
  while (input[0][0] == '+' || input[0][0] == '-') {
    char op = input[0][0];
    ++*input;
    parse_mul_div_rem(program, start, input, params_count);
    program->items[program->len++] = (EEInstr) {
      op == '+' ? EEInstrKindAdd : EEInstrKindSub,
      {},
    };
  }
}

static void parse_expr(EEProgram *program, char *start,
                       char **input, unsigned int *params_count) {
  parse_add_sub(program, start, input, params_count);
}

int main(void) {
  srand(time(NULL));

  fputs("Expression ["DEFAULT_EXPR"]: ", stdout);
  fflush(stdout);

  char input[1024];
  if (!fgets(input, sizeof(input), stdin))
    return 1;

  unsigned int len = strlen(input);
  if (len > 0)
    input[len - 1] = '\0';

  if (input[0] == '\0')
    sprintf(input, DEFAULT_EXPR);

  EEProgram ref_program;
  ref_program.len = 0;
  ref_program.cap = 1024;
  ref_program.items = alloca(ref_program.cap * sizeof(*ref_program.items));
  unsigned int params_count = 0;
  char *input_start = input;
  parse_expr(&ref_program, input_start, &input_start, &params_count);

  if (input_start[0] != '\0')
    parser_error(input_start, input);

  for (unsigned int i = 0; i < sizeof(training_data) / sizeof(training_data[0]); ++i) {
    float *input = alloca(sizeof(float) * params_count);
    for (unsigned int j = 0; j < params_count; ++j)
      input[j] = (float) rand() / RAND_MAX * 128.0;
    training_data[i].input = input;
    training_data[i].output = ee_eval(&ref_program, input);
  }

  // TODO: customize these via cmd
  unsigned int generations_count = 16;
  unsigned int generation_size = 64;
  unsigned int survivors_count = 8;
  EEProgram program =
    ee_train(rand(), params_count, generations_count,
             generation_size, survivors_count, training_data,
             sizeof(training_data) / sizeof(training_data[0]));
  fputs("Result: ", stdout);
  ee_print(stdout, &program);
  putc('\n', stdout);
  ee_destroy(&program);

  return 0;
}
