# Expression Evolution library and CLI tool

This is a very simple single-header library and a CLI tool for simulating evolution of mathematical expressions.

Tool usage: you input expression, then number of generations, tool simulates them using library and gives you the final expression. It should produce the same result as the initial expression.

## Quick start

```shell
cc -o ee -I. cli/main.c -lm
./ee
```

## Idea source

I came up with this idea while researching machine learning methods alternative to mainstream neural networks.
