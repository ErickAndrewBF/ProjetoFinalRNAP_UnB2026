import os
import numpy
from Cython.Build import cythonize
from setuptools import setup, Extension

os.environ["CC"] = "g++"

CPP_CORE_DIR = os.path.join("src", "cbnn", "cpp_core")
EXTENSIONS_DIR = os.path.join("src", "cbnn", "extensions")

base_compile_args = [
    "-std=c++17",
    "-fopenmp",
    "-O3",
    "-Wno-invalid-comparison",
    "-Wno-write-strings",
]

def get_c_cpp_files(path):
    lista = []
    if not os.path.exists(path):
        return lista
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            if name.endswith(".c") or name.endswith(".cpp"):
                lista.append(os.path.join(root, name))
    return lista

lz4_files = [
    f"{CPP_CORE_DIR}/third_party/lz4/lz4.c",
    f"{CPP_CORE_DIR}/third_party/lz4/lz4file.c",
    f"{CPP_CORE_DIR}/third_party/lz4/lz4frame.c",
    f"{CPP_CORE_DIR}/third_party/lz4/lz4hc.c",
    f"{CPP_CORE_DIR}/third_party/lz4/xxhash.c",
]

snappy_files = [
    f"{CPP_CORE_DIR}/third_party/snappy/snappy.cc",
    f"{CPP_CORE_DIR}/third_party/snappy/snappy-stubs-internal.cc",
    f"{CPP_CORE_DIR}/third_party/snappy/snappy-sinksource.cc",
]

zstd_files = [
    f"{CPP_CORE_DIR}/third_party/zstd/common/entropy_common.c",
    f"{CPP_CORE_DIR}/third_party/zstd/common/error_private.c",
    f"{CPP_CORE_DIR}/third_party/zstd/common/pool.c",
    f"{CPP_CORE_DIR}/third_party/zstd/common/xxhash.c",
    f"{CPP_CORE_DIR}/third_party/zstd/common/fse_decompress.c",
    f"{CPP_CORE_DIR}/third_party/zstd/common/threading.c",
    f"{CPP_CORE_DIR}/third_party/zstd/common/zstd_common.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/fse_compress.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/hist.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/huf_compress.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_compress.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_compress_literals.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_compress_sequences.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_compress_superblock.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_double_fast.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_fast.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_lazy.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_ldm.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstdmt_compress.c",
    f"{CPP_CORE_DIR}/third_party/zstd/compress/zstd_opt.c",
    f"{CPP_CORE_DIR}/third_party/zstd/decompress/huf_decompress.c",
    f"{CPP_CORE_DIR}/third_party/zstd/decompress/zstd_ddict.c",
    f"{CPP_CORE_DIR}/third_party/zstd/decompress/zstd_decompress_block.c",
    f"{CPP_CORE_DIR}/third_party/zstd/decompress/zstd_decompress.c",
]

brotli_files = get_c_cpp_files(f"{CPP_CORE_DIR}/third_party/brotli/")
lzf_files = get_c_cpp_files(f"{CPP_CORE_DIR}/third_party/lzf/")
quicklz_files = get_c_cpp_files(f"{CPP_CORE_DIR}/third_party/quicklz/")
fse_huff_files = get_c_cpp_files(f"{CPP_CORE_DIR}/third_party/fse_huff/")
onlinerlbwt_files = get_c_cpp_files(f"{CPP_CORE_DIR}/third_party/onlinerlbwt/")

fsst_files = [
    f"{CPP_CORE_DIR}/third_party/fsst/fsst.cpp",
    f"{CPP_CORE_DIR}/third_party/fsst/fsst_avx512.cpp",
    f"{CPP_CORE_DIR}/third_party/fsst/libfsst12.cpp"
]

ext_modules = [
    Extension(
        name="src.cbnn.extensions.bruteforce_gzip_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_gzip_string_compressors.pyx"],
        language="c++",
        extra_compile_args=base_compile_args + ["-lz"],
        extra_link_args=base_compile_args + ["-lz"],
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_shoco_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_shoco_string_compressors.pyx"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_zlib_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_zlib_string_compressors.pyx"],
        language="c++",
        extra_compile_args=base_compile_args + ["-lz"],
        extra_link_args=base_compile_args + ["-lz"],
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_lzma_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_lzma_string_compressors.pyx"],
        language="c++",
        extra_compile_args=base_compile_args + ["-lz"],
        extra_link_args=base_compile_args + ["-lz"],
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_smaz_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_smaz_string_compressors.pyx"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_lz4_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_lz4_string_compressors.pyx"] + lz4_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_snappy_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_snappy_string_compressors.pyx"] + snappy_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_zstd_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_zstd_string_compressors.pyx"] + zstd_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_lzav_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_lzav_string_compressors.pyx"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_brotli_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_brotli_string_compressors.pyx"] + brotli_files,
        include_dirs=[f"{CPP_CORE_DIR}/third_party/brotli/include"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_lzf_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_lzf_string_compressors.pyx"] + lzf_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_fsst_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_fsst_string_compressors.pyx"] + fsst_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_quicklz_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_quicklz_string_compressors.pyx"] + quicklz_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_fse_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_fse_string_compressors.pyx"] + fse_huff_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_huff0_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_huff0_string_compressors.pyx"] + fse_huff_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.extensions.bruteforce_onlinerlbwt_string_compressors",
        sources=[f"{EXTENSIONS_DIR}/bruteforce_onlinerlbwt_string_compressors.pyx"] + onlinerlbwt_files,
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.cpp_core.seq_algorithms.seq_levenshtein",
        sources=[f"{CPP_CORE_DIR}/seq_algorithms/seq_levenshtein.pyx", f"{CPP_CORE_DIR}/seq_algorithms/levenshtein.cpp"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.cpp_core.seq_algorithms.seq_damerau",
        sources=[f"{CPP_CORE_DIR}/seq_algorithms/seq_damerau.pyx", f"{CPP_CORE_DIR}/seq_algorithms/damerau.cpp"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.cpp_core.seq_algorithms.seq_jarowinkler",
        sources=[f"{CPP_CORE_DIR}/seq_algorithms/seq_jarowinkler.pyx", f"{CPP_CORE_DIR}/seq_algorithms/jarowinkler.cpp"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
    Extension(
        name="src.cbnn.cpp_core.seq_algorithms.seq_simonwhite",
        sources=[f"{CPP_CORE_DIR}/seq_algorithms/seq_simonwhite.pyx", f"{CPP_CORE_DIR}/seq_algorithms/simonwhite.cpp"],
        language="c++",
        extra_compile_args=base_compile_args,
        extra_link_args=base_compile_args,
    ),
]

if __name__ == "__main__":
    setup(
        name="hybrid_cbnn_backends",
        ext_modules=cythonize(ext_modules, compiler_directives={'language_level': "3"}),
        include_dirs=[numpy.get_include(), CPP_CORE_DIR],
        zip_safe=False,
    )