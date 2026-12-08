# Source before running anything in envs/robotwin (Day-0 findings, 2026-12-08)
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}   # SAPIEN libvulkan lookup hardcodes x86_64 path
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json                          # skip mesa ICD probing; force NVIDIA
