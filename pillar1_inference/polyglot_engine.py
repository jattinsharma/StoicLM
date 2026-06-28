"""
StoicLM — Self-Compiling Polyglot Engine (Runtime Mutation)
=============================================================
Allows StoicLM to physically rewrite its own core logic in faster languages
(like C) at runtime, compile it, and hot-swap the binaries into its own memory.

If a Python function is detected as a bottleneck, the PolyglotEngine:
    1. Uses the LLM to translate the Python function into highly optimized C.
    2. Writes the C code to disk.
    3. Invokes the local C compiler (gcc or cl) to compile it into a shared library (.so / .dll).
    4. Uses `ctypes` to load the binary into the running Python process.
    5. Transparently replaces the Python function pointer with the C binary pointer.

This is machine evolution.
"""

import ctypes
import inspect
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from pillar1_inference.llm_inference import InferenceEngine

# Directory for compiled hot-swap modules
HOT_SWAP_DIR = Path(__file__).parent.parent / "data" / "hot_swaps"
HOT_SWAP_DIR.mkdir(parents=True, exist_ok=True)


class PolyglotEngine:
    def __init__(self, engine: InferenceEngine):
        self.engine = engine
        self._compiled_cache = {}

    def has_compiler(self) -> bool:
        """Check if gcc is available on the system."""
        try:
            subprocess.run(["gcc", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def optimize_function(self, func: Callable, arg_types: list, restype: Any) -> Callable:
        """
        Takes a Python function, translates it to C, compiles it, and returns the C version.
        If compilation fails or no compiler exists, returns the original Python function.
        """
        func_name = func.__name__
        
        # Check cache
        if func_name in self._compiled_cache:
            return self._compiled_cache[func_name]

        if not self.has_compiler():
            print(f"[Polyglot] No C compiler found. Cannot optimize '{func_name}'.")
            return func

        try:
            source_code = inspect.getsource(func)
        except Exception as e:
            print(f"[Polyglot] Could not get source for '{func_name}': {e}")
            return func

        print(f"[Polyglot] Optimizing '{func_name}' -> Translating to C...")
        
        # 1. Translate to C using LLM
        c_code = self._translate_to_c(func_name, source_code)
        if not c_code:
            print(f"[Polyglot] Failed to translate '{func_name}'.")
            return func

        # 2. Save C code
        c_file = HOT_SWAP_DIR / f"{func_name}.c"
        dll_file = HOT_SWAP_DIR / f"{func_name}.dll"  # Windows
        if os.name == 'posix':
            dll_file = HOT_SWAP_DIR / f"{func_name}.so"
            
        c_file.write_text(c_code, encoding="utf-8")

        # 3. Compile
        print(f"[Polyglot] Compiling '{func_name}' to binary...")
        try:
            # gcc -shared -o func.dll func.c -fPIC -O3
            cmd = ["gcc", "-shared", "-o", str(dll_file), str(c_file), "-fPIC", "-O3"]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode != 0:
                print(f"[Polyglot] Compilation failed:\n{result.stderr}")
                return func
        except Exception as e:
            print(f"[Polyglot] Compilation error: {e}")
            return func

        # 4. Load binary via ctypes
        print(f"[Polyglot] Hot-swapping binary for '{func_name}' into memory.")
        try:
            # Load library
            lib = ctypes.CDLL(str(dll_file))
            c_func = getattr(lib, func_name)
            
            # Setup types
            c_func.argtypes = arg_types
            c_func.restype = restype
            
            # Cache and return
            self._compiled_cache[func_name] = c_func
            return c_func
        except Exception as e:
            print(f"[Polyglot] Failed to load binary: {e}")
            return func

    def _translate_to_c(self, func_name: str, py_source: str) -> Optional[str]:
        """Ask the LLM to translate Python to strict, C99 compatible C code."""
        prompt = f"""You are a low-level systems optimizer. 
Translate the following Python function into highly optimized C code.

RULES:
1. The C function name MUST exactly match the Python function name: '{func_name}'
2. Use standard C libraries (#include <stdio.h>, <stdlib.h>, <string.h>, <math.h>).
3. If the Python function takes a list/array, pass a C array pointer and a length parameter.
4. Output ONLY the raw C code. Do not include markdown formatting (like ```c) or explanations.

PYTHON CODE:
{py_source}
"""
        try:
            raw_c = self.engine.generate(prompt, max_new_tokens=1024, temperature=0.1)
            # Strip markdown if the LLM ignored instructions
            if "```c" in raw_c:
                start = raw_c.find("```c") + 4
                end = raw_c.rfind("```")
                raw_c = raw_c[start:end]
            elif "```" in raw_c:
                start = raw_c.find("```") + 3
                end = raw_c.rfind("```")
                raw_c = raw_c[start:end]
                
            return raw_c.strip()
        except Exception as e:
            print(f"[Polyglot] LLM translation error: {e}")
            return None

# Utility decorator for easy hot-swapping
def auto_optimize(engine: InferenceEngine, arg_types: list, restype: Any):
    """Decorator to automatically compile a Python function to C on first run."""
    def decorator(func):
        polyglot = PolyglotEngine(engine)
        optimized_func = None

        def wrapper(*args, **kwargs):
            nonlocal optimized_func
            if optimized_func is None:
                optimized_func = polyglot.optimize_function(func, arg_types, restype)
            return optimized_func(*args, **kwargs)
        return wrapper
    return decorator
