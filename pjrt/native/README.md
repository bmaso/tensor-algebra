# PJRT C API header and layouts

- `pjrt_c_api.h`: the PJRT C API header (Apache License 2.0, from OpenXLA), PJRT C API 0.120.
- `xla-commit.txt`: the XLA commit the header, and the macOS plugin, come from.
- `gen_layout.c`: prints the struct sizes, field offsets and enum values the bindings use, as
  `pjrt/src/main/scala/bmaso/tensoralg/pjrt/Layout.scala`.

The bindings never compute a layout by hand. After updating the header, regenerate them from the
repository root:

```
cc -I pjrt/native pjrt/native/gen_layout.c -o /tmp/gen_layout
/tmp/gen_layout > pjrt/src/main/scala/bmaso/tensoralg/pjrt/Layout.scala
```

One generated file serves macOS on Apple Silicon and 64-bit Linux, which lay out these structs
the same way (LP64).

## Plugins

Plugins are not part of the repository. The tests use the plugin named by the
`TENSORALG_PJRT_PLUGIN` environment variable, the path of the library itself, and are skipped
when it isn't set:

```
TENSORALG_PJRT_PLUGIN=/path/to/pjrt_c_api_cpu_plugin.so sbt test
```

The macOS CPU plugin is built from the XLA sources at the commit in `xla-commit.txt`, with
Bazel and the Command Line Tools' clang:

```
python3 configure.py --backend=CPU
bazel build --config=macos --features=-layering_check --host_features=-layering_check \
  //xla/pjrt/c:pjrt_c_api_cpu_plugin.so
```

Its file name ends in `.so`, as Bazel names it, although it is a macOS dynamic library. How to
obtain a plugin on each platform is documented with the PJRT executor.
