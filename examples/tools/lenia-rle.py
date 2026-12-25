#!/usr/bin/env python3
"""Decodes a 2-D pattern of Bert Chan's Lenia from its run-length encoding, as the function
rle2arr of Chan's LeniaND.py does, and prints its cells as rows of integers from 0 to 255:
how Orbium.scala's table was made.

    python3 examples/tools/lenia-rle.py Lenia/Python/animals.json "Orbium unicaudatus"

The encoding and the decoding are Chan's, from https://github.com/Chakazul/Lenia, under this
license:

MIT License

Copyright (c) 2018 Bert Chan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import json
import sys


def ch2val(c):
    """A cell's value, 0 to 255, from its one or two characters."""
    if c in '.b':
        return 0
    if c == 'o':
        return 255
    if len(c) == 1:
        return ord(c) - ord('A') + 1
    return (ord(c[0]) - ord('p')) * 24 + (ord(c[1]) - ord('A') + 25)


def rle2rows(st):
    """The rows of a 2-D pattern: '$' ends a row (a count before it adds empty rows), a count
    before a value repeats it, and short rows are padded with 0."""
    rows, row, last, count = [], [], '', ''
    for ch in st.rstrip('!') + '$':
        if ch.isdigit():
            count += ch
        elif ch in 'pqrstuvwxy@':
            last = ch
        else:
            if last + ch == '$':
                rows.append(row)
                rows.extend([] for _ in range(int(count or 1) - 1))
                row = []
            else:
                row.extend([ch2val(last + ch)] * int(count or 1))
            last, count = '', ''
    width = max(len(r) for r in rows)
    return [r + [0] * (width - len(r)) for r in rows]


def main():
    path, name = sys.argv[1], sys.argv[2]
    animal = next(a for a in json.load(open(path)) if a['name'] == name)
    rows = rle2rows(animal['cells'])
    print(f"// {name}: {len(rows[0])} x {len(rows)}, params {json.dumps(animal['params'])}")
    for r in rows:
        print('    ' + ', '.join(f'{v:3d}' for v in r) + ',')


if __name__ == '__main__':
    main()
