"""Build simulated ``nvidia-smi -q -x`` output."""

from __future__ import annotations


def process(pid, kind="G", name="/usr/lib/xorg/Xorg", memory="22 MiB") -> str:
    return (
        "<process_info><gpu_instance_id>N/A</gpu_instance_id>"
        "<compute_instance_id>N/A</compute_instance_id>"
        f"<pid>{pid}</pid><type>{kind}</type><process_name>{name}</process_name>"
        f"<used_memory>{memory}</used_memory></process_info>"
    )


def smi_xml(*processes: str, used: str = "350 MiB") -> str:
    return f"""<?xml version="1.0" ?>
<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v12.dtd">
<nvidia_smi_log>
  <timestamp>Fri Apr 17 22:50:00 2026</timestamp>
  <driver_version>580.126.09</driver_version>
  <attached_gpus>1</attached_gpus>
  <gpu id="00000000:01:00.0">
    <product_name>NVIDIA GeForce RTX 3090</product_name>
    <fb_memory_usage>
      <total>24576 MiB</total><reserved>300 MiB</reserved>
      <used>{used}</used><free>24226 MiB</free>
    </fb_memory_usage>
    <processes>{"".join(processes)}</processes>
    <accounted_processes></accounted_processes>
  </gpu>
</nvidia_smi_log>
"""
