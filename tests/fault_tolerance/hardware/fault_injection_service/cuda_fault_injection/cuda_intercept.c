/*
 * CUDA Intercept Library
 *
 * This library intercepts CUDA calls and returns appropriate error codes
 * to simulate various GPU failures (XIDs).
 *
 * Supported XID types (set via CUDA_XID_TYPE environment variable):
 *   79  - GPU fell off bus (CUDA_ERROR_NO_DEVICE) - DEFAULT
 *   48  - Double-bit ECC error (CUDA_ERROR_ECC_UNCORRECTABLE)
 *   94  - Contained ECC error (CUDA_ERROR_ECC_UNCORRECTABLE)
 *   95  - Uncontained error (CUDA_ERROR_UNKNOWN)
 *   43  - GPU stopped responding (CUDA_ERROR_LAUNCH_TIMEOUT)
 *   74  - NVLink error (CUDA_ERROR_PEER_ACCESS_UNSUPPORTED)
 *
 * GPU-Specific Targeting:
 *   Set CUDA_FAULT_GPU_ID=N to inject faults only on GPU N
 *   Logs will show:
 *     ✓ = Injection happening (GPU matches target)
 *     ✗ = Not injecting (GPU doesn't match target)
 *     ○ = Target GPU but injection disabled
 *
 * Toggle File Priority:
 *   The toggle file (/host-fault/cuda_fault_enabled) is checked on every call
 *   and overrides the environment variable if present. This allows runtime
 *   toggling of faults during tests.
 *
 * Compile:
 *   gcc -shared -fPIC -ldl cuda_intercept.c -o cuda_intercept.so
 *
 * Use:
 *   export CUDA_FAULT_INJECTION_ENABLED=0  # Start disabled
 *   export CUDA_XID_TYPE=74  # NVLink error
 *   export CUDA_FAULT_GPU_ID=2  # Target only GPU 2
 *   LD_PRELOAD=/path/to/cuda_intercept.so python -m vllm.entrypoints.api_server
 *   # Later: write "1" to /host-fault/cuda_fault_enabled to enable
 */

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int cudaError_t;
typedef struct cudaDeviceProp_st {
  char name[256];
  size_t totalGlobalMem;
  // ... other fields (we don't need them)
} cudaDeviceProp;

// CUDA error codes (from cuda_runtime_api.h)
#define cudaSuccess 0
#define cudaErrorNoDevice 100               // XID 79: GPU fell off bus
#define cudaErrorEccUncorrectable 214       // XID 48, 94: ECC errors
#define cudaErrorUnknown 999                // XID 95: Uncontained error
#define cudaErrorLaunchTimeout 6            // XID 43: GPU stopped responding
#define cudaErrorPeerAccessUnsupported 217  // XID 74: NVLink error

// XID error type mapping
typedef struct {
  int xid;
  cudaError_t cuda_error;
  const char* description;
} xid_mapping_t;

static const xid_mapping_t xid_mappings[] = {
    {79, cudaErrorNoDevice, "GPU fell off bus"},
    {48, cudaErrorEccUncorrectable, "Double-bit ECC error"},
    {94, cudaErrorEccUncorrectable, "Contained ECC error"},
    {95, cudaErrorUnknown, "Uncontained error"},
    {43, cudaErrorLaunchTimeout, "GPU stopped responding"},
    {74, cudaErrorPeerAccessUnsupported, "NVLink error"},
    {0, 0, NULL}  // Sentinel
};

// Get XID type and corresponding CUDA error
// Supports runtime toggling via /tmp/cuda_fault_enabled file
// Supports GPU-specific targeting via CUDA_FAULT_GPU_ID
static void
get_fault_config(int* inject, int* xid_type, cudaError_t* error_code)
{
  static int initialized = 0;
  static int env_inject = 0;   // From environment variable
  static int cached_xid = 79;  // Default to XID 79
  static cudaError_t cached_error = cudaErrorNoDevice;
  static int target_gpu_id = -1;  // -1 = all GPUs, >=0 = specific GPU only

  if (!initialized) {
    // Check if injection is enabled via environment
    char* env = getenv("CUDA_FAULT_INJECTION_ENABLED");
    if (env) {
      env_inject = (strcmp(env, "1") == 0 || strcmp(env, "true") == 0);
    }

    // Get target GPU ID (if specified)
    char* gpu_env = getenv("CUDA_FAULT_GPU_ID");
    if (gpu_env) {
      target_gpu_id = atoi(gpu_env);
      fprintf(stderr, "[CUDA FAULT INJECTION] Targeting GPU %d only\n", target_gpu_id);
    } else {
      fprintf(stderr, "[CUDA FAULT INJECTION] Targeting ALL GPUs\n");
    }

    // Get XID type
    char* xid_env = getenv("CUDA_XID_TYPE");
    if (xid_env) {
      cached_xid = atoi(xid_env);

      // Find corresponding CUDA error
      int found = 0;
      for (int i = 0; xid_mappings[i].description != NULL; i++) {
        if (xid_mappings[i].xid == cached_xid) {
          cached_error = xid_mappings[i].cuda_error;
          fprintf(
              stderr, "[CUDA FAULT INJECTION] Library loaded - XID %d (%s)\n", cached_xid, xid_mappings[i].description);
          found = 1;
          break;
        }
      }

      if (!found) {
        fprintf(stderr, "[CUDA FAULT INJECTION] WARNING: Unknown XID %d, defaulting to XID 79\n", cached_xid);
        cached_xid = 79;
        cached_error = cudaErrorNoDevice;
      }
    }

    initialized = 1;
  }

  // Runtime toggle: Check node-persistent fault marker on EVERY call
  // Use hostPath (/host-fault) so fault persists across pod restarts on same node
  // Pod reschedules to different node → no file there → automatic recovery!
  int runtime_inject = env_inject;  // Default to env var

  // Check hostPath first (persistent across restarts on same node)
  FILE* toggle_file = fopen("/host-fault/cuda_fault_enabled", "r");
  if (toggle_file) {
    char toggle_value[4] = {0};
    if (fgets(toggle_value, sizeof(toggle_value), toggle_file)) {
      runtime_inject = (toggle_value[0] == '1');
    }
    fclose(toggle_file);
  } else {
    // Fallback to ephemeral /tmp for backwards compatibility
    toggle_file = fopen("/tmp/cuda_fault_enabled", "r");
    if (toggle_file) {
      char toggle_value[4] = {0};
      if (fgets(toggle_value, sizeof(toggle_value), toggle_file)) {
        runtime_inject = (toggle_value[0] == '1');
      }
      fclose(toggle_file);
    }
  }

  *inject = runtime_inject;
  *xid_type = cached_xid;
  *error_code = cached_error;
}

// Check if fault should be injected on current GPU
static int
should_inject_fault()
{
  int inject, xid;
  cudaError_t error;
  get_fault_config(&inject, &xid, &error);
  
  if (!inject) {
    return 0;  // Injection disabled
  }
  
  // Check if we're targeting a specific GPU
  static int target_gpu_id = -2;  // -2 = uninitialized, -1 = all GPUs
  if (target_gpu_id == -2) {
    char* gpu_env = getenv("CUDA_FAULT_GPU_ID");
    target_gpu_id = gpu_env ? atoi(gpu_env) : -1;
  }
  
  // If targeting all GPUs, inject immediately
  if (target_gpu_id < 0) {
    return 1;
  }
  
  // Get current GPU device to check if it matches target
  int current_device = -1;
  typedef cudaError_t (*cudaGetDevice_t)(int*);
  cudaGetDevice_t real_get_device = (cudaGetDevice_t)dlsym(RTLD_NEXT, "cudaGetDevice");
  
  if (real_get_device && real_get_device(&current_device) == cudaSuccess) {
    // Only inject if current device matches target
    if (current_device == target_gpu_id) {
      static int first_match = 1;
      if (first_match) {
        fprintf(stderr, "[CUDA FAULT INJECTION] ✓ Current GPU %d matches target GPU %d - INJECTING\n", 
                current_device, target_gpu_id);
        first_match = 0;
      }
      return 1;
    } else {
      static int logged_mismatches[16] = {0};  // Track which GPUs we've logged
      if (current_device >= 0 && current_device < 16 && !logged_mismatches[current_device]) {
        fprintf(stderr, "[CUDA FAULT INJECTION] ✗ Current GPU %d != target GPU %d - NOT INJECTING\n", 
                current_device, target_gpu_id);
        logged_mismatches[current_device] = 1;
      }
    }
  }
  
  return 0;  // Don't inject on this GPU
}

// Get the error code to return
static cudaError_t
get_error_code()
{
  int inject, xid;
  cudaError_t error;
  get_fault_config(&inject, &xid, &error);
  return error;
}

// Log helper
static void
log_intercept(const char* func_name, cudaError_t error_code)
{
  int inject, xid;
  cudaError_t err;
  get_fault_config(&inject, &xid, &err);
  
  // Get current GPU for context
  int current_gpu = -1;
  typedef cudaError_t (*cudaGetDevice_t)(int*);
  cudaGetDevice_t real_get_device = (cudaGetDevice_t)dlsym(RTLD_NEXT, "cudaGetDevice");
  if (real_get_device) {
    real_get_device(&current_gpu);
  }
  
  fprintf(stderr, "[XID %d SIM] GPU %d: %s() -> ERROR %d\n", 
          xid, current_gpu, func_name, error_code);
}

// Intercept: Get device count
cudaError_t
cudaGetDeviceCount(int* count)
{
  if (should_inject_fault()) {
    cudaError_t error = get_error_code();
    log_intercept("cudaGetDeviceCount", error);
    if (count)
      *count = 0;
    return error;
  }

  // If disabled, call real function
  typedef cudaError_t (*real_func_t)(int*);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaGetDeviceCount");
  if (real_func) {
    return real_func(count);
  }
  return cudaErrorNoDevice;
}

// Intercept: Set device
cudaError_t
cudaSetDevice(int device)
{
  // Check if we're targeting a specific GPU
  static int target_gpu_id = -2;  // -2 = uninitialized
  if (target_gpu_id == -2) {
    char* gpu_env = getenv("CUDA_FAULT_GPU_ID");
    target_gpu_id = gpu_env ? atoi(gpu_env) : -1;
  }
  
  // Check if injection is enabled
  int inject_enabled, xid;
  cudaError_t error;
  get_fault_config(&inject_enabled, &xid, &error);
  
  // For GPU-specific targeting, check if this is the target device
  int should_inject = 0;
  if (target_gpu_id < 0) {
    // Targeting all GPUs - use normal check
    should_inject = should_inject_fault();
    if (should_inject) {
      fprintf(stderr, "[CUDA FAULT INJECTION] cudaSetDevice(%d) - ALL GPUs targeted, INJECTING XID %d\n", 
              device, xid);
    }
  } else if (device == target_gpu_id) {
    // This is the target GPU - check if injection is enabled
    should_inject = inject_enabled;
    
    static int was_disabled = 1;  // Track state transitions
    
    if (should_inject) {
      if (was_disabled) {
        // State transition: DISABLED -> ENABLED
        fprintf(stderr, "\n[CUDA FAULT INJECTION] ⚡ INJECTION NOW ENABLED - Starting fault injection on GPU %d (XID %d)\n\n", 
                device, xid);
        was_disabled = 0;
      }
      fprintf(stderr, "[CUDA FAULT INJECTION] ✓ cudaSetDevice(%d) - TARGET GPU MATCH, INJECTING XID %d!\n", 
              device, xid);
    } else {
      // Only log the "disabled" message once to avoid spam
      static int logged_disabled = 0;
      if (!logged_disabled) {
        fprintf(stderr, "[CUDA FAULT INJECTION] ○ cudaSetDevice(%d) - TARGET GPU but injection DISABLED (will enable after delay)\n", 
                device);
        logged_disabled = 1;
      }
    }
  } else {
    // Not the target GPU - only log once per GPU
    static int logged_non_target[16] = {0};
    if (device >= 0 && device < 16 && !logged_non_target[device] && inject_enabled) {
      fprintf(stderr, "[CUDA FAULT INJECTION] ✗ cudaSetDevice(%d) - NOT target GPU %d, passing through\n", 
              device, target_gpu_id);
      logged_non_target[device] = 1;
    }
  }
  
  if (should_inject) {
    cudaError_t error = get_error_code();
    log_intercept("cudaSetDevice", error);
    return error;
  }

  typedef cudaError_t (*real_func_t)(int);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaSetDevice");
  if (real_func) {
    return real_func(device);
  }
  return cudaErrorNoDevice;
}

// Intercept: Get device
cudaError_t
cudaGetDevice(int* device)
{
  if (should_inject_fault()) {
    cudaError_t error = get_error_code();
    log_intercept("cudaGetDevice", error);
    return error;
  }

  typedef cudaError_t (*real_func_t)(int*);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaGetDevice");
  if (real_func) {
    return real_func(device);
  }
  return cudaErrorNoDevice;
}

// Intercept: Malloc
cudaError_t
cudaMalloc(void** devPtr, size_t size)
{
  if (should_inject_fault()) {
    cudaError_t error = get_error_code();
    log_intercept("cudaMalloc", error);
    return error;
  }

  typedef cudaError_t (*real_func_t)(void**, size_t);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaMalloc");
  if (real_func) {
    return real_func(devPtr, size);
  }
  return cudaErrorNoDevice;
}

// Intercept: Free
cudaError_t
cudaFree(void* devPtr)
{
  if (should_inject_fault()) {
    cudaError_t error = get_error_code();
    log_intercept("cudaFree", error);
    return error;
  }

  typedef cudaError_t (*real_func_t)(void*);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaFree");
  if (real_func) {
    return real_func(devPtr);
  }
  return cudaErrorNoDevice;
}

// Intercept: Memcpy
cudaError_t
cudaMemcpy(void* dst, const void* src, size_t count, int kind)
{
  if (should_inject_fault()) {
    cudaError_t error = get_error_code();
    log_intercept("cudaMemcpy", error);
    return error;
  }

  typedef cudaError_t (*real_func_t)(void*, const void*, size_t, int);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaMemcpy");
  if (real_func) {
    return real_func(dst, src, count, kind);
  }
  return cudaErrorNoDevice;
}

// Intercept: Device synchronize
cudaError_t
cudaDeviceSynchronize(void)
{
  if (should_inject_fault()) {
    cudaError_t error = get_error_code();
    log_intercept("cudaDeviceSynchronize", error);
    return error;
  }

  typedef cudaError_t (*real_func_t)(void);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaDeviceSynchronize");
  if (real_func) {
    return real_func();
  }
  return cudaErrorNoDevice;
}

// Intercept: Get device properties
cudaError_t
cudaGetDeviceProperties(cudaDeviceProp* prop, int device)
{
  if (should_inject_fault()) {
    cudaError_t error = get_error_code();
    log_intercept("cudaGetDeviceProperties", error);
    return error;
  }

  typedef cudaError_t (*real_func_t)(cudaDeviceProp*, int);
  real_func_t real_func = (real_func_t)dlsym(RTLD_NEXT, "cudaGetDeviceProperties");
  if (real_func) {
    return real_func(prop, device);
  }
  return cudaErrorNoDevice;
}
