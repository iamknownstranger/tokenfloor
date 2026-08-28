# flagparse

A deliberately tiny argument parser, used as a tier-1 synthetic task.

The bug is real (a leading `-` is assumed to introduce a flag, so `-5` is
misread) and the fix is a few lines, which is the point: a 1.5B model on a CPU
runner should be able to solve it. Tasks that nothing can solve produce no
frontier.
