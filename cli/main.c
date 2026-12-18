#include <time.h>

#define EE_IMPLEMENTATION
#include "ee.h"

static EETrainingEntry training_data[64];

int main(void) {
  srand(time(NULL));

  // TODO: customize this program via stdin
  EEInstr ref_ee_program[] = {
    { EEInstrKindParam, { .param = 0 } },
    { EEInstrKindParam, { .param = 1 } },
    { EEInstrKindAdd, {} },
  };

  EEProgram ref_program = {
    ref_ee_program,
    sizeof(ref_ee_program) / sizeof(ref_ee_program[0]),
    sizeof(ref_ee_program) / sizeof(ref_ee_program[0]),
  };

  for (unsigned int i = 0; i < sizeof(training_data) / sizeof(training_data[0]); ++i) {
    float *input = alloca(sizeof(float) * 2);
    input[0] = (float) rand() / RAND_MAX * 128.0;
    input[1] = (float) rand() / RAND_MAX * 128.0;
    training_data[i].input = input;
    training_data[i].output = ee_eval(&ref_program, input);
  }

  // TODO: customize these via cmd
  unsigned int generations_count = 16;
  unsigned int generation_size = 64;
  unsigned int survivors_count = 8;
  EEProgram program =
    ee_train(rand(), 2, generations_count,
             generation_size, survivors_count, training_data,
             sizeof(training_data) / sizeof(training_data[0]));
  ee_print(stdout, &program);
  putc('\n', stdout);
  ee_destroy(&program);

  return 0;
}
