package bmaso.tensoralg.examples.lenia

/** Orbium unicaudatus, Lenia's best-known creature: a glider about 20 cells across, for a
  * kernel of radius 13 with one ring, and μ = 0.15 and σ = 0.015, stepped with dt = 0.1, with
  * the polynomial kernel core and growth function that Chan's Python versions give its
  * `kn = 1` and `gn = 1`.
  *
  * Its cells are copied from Bert Chan's Lenia, https://github.com/Chakazul/Lenia: the entry
  * "Orbium unicaudatus" of `Python/animals.json`, decoded from Chan's run-length encoding by
  * `examples/tools/lenia-rle.py` (which reproduces his own decoder's result exactly), each
  * value in 255ths. They are used under Chan's license:
  *
  * {{{
  * MIT License
  *
  * Copyright (c) 2018 Bert Chan
  *
  * Permission is hereby granted, free of charge, to any person obtaining a copy
  * of this software and associated documentation files (the "Software"), to deal
  * in the Software without restriction, including without limitation the rights
  * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  * copies of the Software, and to permit persons to whom the Software is
  * furnished to do so, subject to the following conditions:
  *
  * The above copyright notice and this permission notice shall be included in all
  * copies or substantial portions of the Software.
  *
  * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  * SOFTWARE.
  * }}}
  */
object Orbium:

  /** The pattern's width and height, in cells. */
  val Size = 20

  /** The cells, row by row (each row one value of `_Y`, from 0), in 255ths. */
  val cells255: IArray[Int] = IArray(
      0,   0,   0,   0,   0,   0,   0,  13,   4,   0,   0,   0,   0,   0,   0,  60,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,  35,  53,  54,  21,  18,  25,  26,  18,   1,  65,   0,   0,   0,   0,
      0,   0,   0,   0,   0,  22,  68,  91,  98,  87,  48,  47,  44,  47,  45,  27,  89,   0,   0,   0,
      0,   0,   0,   0,   3,  17,  89, 116, 119,  97,  33,  20,  14,  16,  31,  55, 180,   0,   0,   0,
      0,   0,   0,   9,  33,  47,  87, 103,  98,  72,  34,   0,   0,   0,   0,  12, 102,  84,   0,   0,
      1,   0,   4,  35,  43,  34,  28,  63,  69,  67,  53,   0,   0,   0,   0,   0,   5, 220,   0,   0,
     60,   0,  26,  44,  20,   0,   0,  51,  79,  94,  95,  61,   0,   0,   0,   0,   0, 116,  40,   0,
      0,  31,  47,  28,   0,   0,   0,  69, 109, 129, 137, 130,   0,   0,   0,   0,   0,   0, 132,   0,
      0, 150,  55,   8,   0,   0,   0,  48, 135, 162, 174, 174, 107,   0,   0,   0,   0,   0, 109,   0,
      0, 141,  60,   0,   0,   0,   0,   7, 158, 193, 214, 218, 206,  27,   0,   0,   0,   0,  72,  25,
      0,   0, 152,   0,   0,   0,   0,   0, 170, 223, 245, 253, 248, 143,   0,   0,   0,   0,  57,  36,
      0,   0, 214,   0,   0,   0,   0,   0, 129, 247, 255, 255, 255, 233,  71,   0,   0,   6,  56,  34,
      0,   0, 141,  19,   0,   0,   0,   0,  85, 255, 255, 250, 255, 248, 142,  40,  13,  30,  62,  22,
      0,   0,   8, 114,   0,   0,   0,   0,  45, 217, 255, 228, 220, 221, 166,  85,  50,  55,  59,  10,
      0,   0,   0, 108,  29,   0,   0,   0,  29, 158, 224, 210, 199, 189, 156, 104,  75,  68,  42,   0,
      0,   0,   0,  20,  85,  19,   0,   0,  30, 108, 172, 184, 173, 160, 134, 103,  79,  57,  16,   0,
      0,   0,   0,   0,  42,  66,  38,  30,  44,  86, 127, 142, 139, 127, 109,  86,  62,  30,   0,   0,
      0,   0,   0,   0,   0,  37,  59,  60,  66,  81,  99, 108, 105,  92,  78,  58,  32,   5,   0,   0,
      0,   0,   0,   0,   0,   0,  18,  43,  58,  64,  70,  71,  66,  59,  42,  24,   5,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,  15,  26,  33,  34,  30,  20,  11,   0,   0,   0,   0,   0,
  )

  /** The cell at column `x` and row `y`, from 0 to 1. */
  def apply(x: Int, y: Int): Double = cells255(x + Size * y) / 255.0

end Orbium
