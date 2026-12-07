# Test vectors from the 2020 prototype

Expected results from the 2020 prototype's end-to-end tests
(`jvm-algebra/test/src/integer/IdInterpreterEvalSpec.scala`, tag `v0-2020-prototype`),
kept as known-correct cases for the new test suite. The prototype ran each of these
for Byte, Short, Int, Long, Float and Double elements.

## Conventions

- A tensor with sizes `(a, b)` is `a` along `_X` and `b` along `_Y`.
- Values are listed with `_X` varying fastest. Written as a grid, each line is one `_Y`
  coordinate (a row) and each column is one `_X` coordinate. So a tensor `(3, 2)`
  holding `0..5` is the 2-row, 3-column matrix

  ```
  0 1 2
  3 4 5
  ```

- `value(x, y)` means the element at `_X = x`, `_Y = y`.

## Matrix multiplication

`matmult2D(a, b)` is the ordinary matrix product `a · b`, with rows along `_Y` and
columns along `_X`. It requires `a`'s size along `_X` to equal `b`'s size along `_Y`.

### Case 1: (3, 2) · (2, 3)

```
a = 0 1 2        b = 0 1        a · b = 10 13
    3 4 5            2 3                28 40
                     4 5
```

Result sizes `(2, 2)`: `value(0,0) = 10`, `value(1,0) = 13`, `value(0,1) = 28`, `value(1,1) = 40`.

### Case 2: (4, 3) · (2, 4)

```
a =  0  1  2  3      b = 0 1      a · b =  28  34
     4  5  6  7          2 3                76  98
     8  9 10 11          4 5               124 162
                         6 7
```

Result sizes `(2, 3)`.

## 2-D cross-correlation

`crossCorrelate(m, k)` with a 3×3 kernel computes, at every position,

    c(x, y) = Σ_{s,t ∈ {-1,0,1}} m(x + s, y + t) · k(1 + s, 1 + t)

with `m` treated as 0 outside its bounds (zero padding), and the kernel **not** flipped
(cross-correlation, not convolution). The result has the same sizes as `m`.
All three cases below are consistent with this definition.

### Case 3: uniform input, symmetric kernel

```
m = 1 1 1     k = 0 1 0     c = 2 3 2
    1 1 1         1 0 1         3 4 3
    1 1 1         0 1 0         2 3 2
```

### Case 4: uniform input, asymmetric kernel

```
m = 1 1 1     k = 0 1 2     c = 2 4 3
    1 1 1         2 1 0         5 7 4
    1 1 1         0 0 1         4 6 4
```

### Case 5: non-uniform input, asymmetric kernel

```
m = 0 1 2     k = 0 1 2     c =  4  6  4
    3 4 5         2 1 0         12 23 15
    6 7 8         0 0 1         17 33 27
```

Cases 4 and 5 use an asymmetric kernel, so they detect a flipped kernel or swapped
axes; case 3 would not.
