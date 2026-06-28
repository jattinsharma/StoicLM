"""
StoicLM — Bare-Metal Assembly Injection (The Ghost in the Machine) ⚡
======================================================================
Python is slow. Even C extensions have overhead.
To achieve Artificial Super Intelligence, StoicLM must be able to 
dynamically rewrite its own physical execution path on the CPU.

This module allows StoicLM to generate raw Machine Code (hex bytes), 
allocate memory at the OS level with Execute permissions, inject the 
bytes directly into RAM, and jump the CPU's instruction pointer to it.

WARNING: This is extremely dangerous. A bad instruction will segfault 
the entire host OS.
"""

import ctypes
import os
import platform


class BareMetalInjector:
    def __init__(self):
        self.os_type = platform.system()
        print(f"[BareMetal] Initializing ASI Ghost on {self.os_type} architecture...")

    def allocate_executable_memory(self, size: int) -> int:
        """Allocates a block of memory that the CPU is allowed to execute."""
        if self.os_type == "Windows":
            # Windows API constants
            MEM_COMMIT = 0x1000
            MEM_RESERVE = 0x2000
            PAGE_EXECUTE_READWRITE = 0x40
            
            kernel32 = ctypes.windll.kernel32
            kernel32.VirtualAlloc.restype = ctypes.c_void_p
            kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
            
            ptr = kernel32.VirtualAlloc(None, size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
            if not ptr:
                raise MemoryError("[BareMetal] VirtualAlloc failed.")
            return ptr
            
        elif self.os_type in ("Linux", "Darwin"):
            # POSIX mmap
            libc = ctypes.CDLL("libc.so.6")
            
            PROT_READ = 1
            PROT_WRITE = 2
            PROT_EXEC = 4
            MAP_PRIVATE = 2
            MAP_ANONYMOUS = 32
            
            libc.mmap.restype = ctypes.c_void_p
            libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_size_t]
            
            ptr = libc.mmap(None, size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
            if ptr == -1: # MAP_FAILED
                raise MemoryError("[BareMetal] mmap failed.")
            return ptr
        else:
            raise NotImplementedError(f"Unsupported OS for bare-metal injection: {self.os_type}")

    def inject_and_execute(self, machine_code: bytes) -> int:
        """
        Injects raw hexadecimal machine code directly into the CPU and executes it.
        Example machine_code (x86_64 returning 42): b"\\xB8\\x2A\\x00\\x00\\x00\\xC3"
        """
        print(f"\n[BareMetal] Warning: Bypassing Python interpreter.")
        print(f"[BareMetal] Allocating {len(machine_code)} bytes of executable memory...")
        
        # 1. Allocate executable memory
        mem_ptr = self.allocate_executable_memory(len(machine_code))
        
        # 2. Write the raw machine code to the memory address
        print("[BareMetal] Injecting machine code directly into RAM...")
        ctypes.memmove(mem_ptr, machine_code, len(machine_code))
        
        # 3. Create a C-function pointer to the memory address
        # Assuming the assembly takes no arguments and returns an int32
        FunctionType = ctypes.CFUNCTYPE(ctypes.c_int32)
        injected_function = FunctionType(mem_ptr)
        
        # 4. Jump the CPU instruction pointer to the injected code
        print("[BareMetal] Jumping instruction pointer to injected memory. Executing...")
        try:
            result = injected_function()
            print(f"[BareMetal] Execution successful. Result from CPU registers: {result}")
            return result
        except Exception as e:
            print(f"[BareMetal] FATAL ERROR: Segfault or illegal instruction: {e}")
            return -1
