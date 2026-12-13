"""Realistic Linux ThinkPad X1 Carbon hardware outputs for simulation and testing."""

from __future__ import annotations

SIMULATED_COMMAND_OUTPUTS: dict[str, str] = {
    "lscpu": """Architecture:                         x86_64
CPU op-mode(s):                       32-bit, 64-bit
Address sizes:                        39 bits physical, 48 bits virtual
Byte Order:                           Little Endian
CPU(s):                               16
On-line CPU(s) list:                  0-15
Vendor ID:                            GenuineIntel
Model name:                           13th Gen Intel(R) Core(TM) i7-1365U
Thread(s) per core:                   2
Core(s) per socket:                   10
Socket(s):                            1
CPU max MHz:                          5200.0000
CPU min MHz:                          400.0000
L1d cache:                            352 KiB (10 instances)
L2 cache:                             7.5 MiB (6 instances)
L3 cache:                             12 MiB (1 instance)
Virtualization:                       VT-x
""",
    "lsblk": """{
   "blockdevices": [
      {
         "name": "nvme0n1",
         "size": "953.9G",
         "type": "disk",
         "mountpoint": null,
         "model": "SAMSUNG MZVL21T0HCLR-00BL7",
         "rota": false,
         "tran": "nvme",
         "children": [
            {
               "name": "nvme0n1p1",
               "size": "512M",
               "type": "part",
               "mountpoint": "/boot/efi",
               "model": null,
               "rota": false,
               "tran": null
            },
            {
               "name": "nvme0n1p2",
               "size": "953.4G",
               "type": "part",
               "mountpoint": "/",
               "model": null,
               "rota": false,
               "tran": null
            }
         ]
      }
   ]
}""",
    "free": """               total        used        free      shared  buff/cache   available
Mem:     16842752000  7420813312  4112506880   421527552  5731459072  9001435136
Swap:     8589934592   214748364  8375186228
""",
    "lspci": """Slot:\t00:00.0
Class:\tHost bridge
Vendor:\tIntel Corporation
Device:\t13th Gen Core Processor Host Bridge/DRAM Registers

Slot:\t00:02.0
Class:\tVGA compatible controller
Vendor:\tIntel Corporation
Device:\tRaptor Lake-P [Iris Xe Graphics]
SVendor:\tLenovo
SDevice:\tThinkPad X1 Carbon Gen 11
Rev:\t04

Slot:\t00:14.3
Class:\tNetwork controller
Vendor:\tIntel Corporation
Device:\tRaptor Lake PCH CNVi WiFi

Slot:\t02:00.0
Class:\tNon-Volatile memory controller
Vendor:\tSamsung Electronics Co Ltd
Device:\tNVMe SSD Controller PM9A1/PM9A3/980PRO
""",
    "dmidecode_memory": """# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.5.0 present.

Handle 0x0011, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tError Correction Type: None
\tMaximum Capacity: 64 GB
\tError Information Handle: Not Provided
\tNumber Of Devices: 2

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0011
\tTotal Width: 64 bits
\tData Width: 64 bits
\tSize: 16 GB
\tForm Factor: SODIMM
\tLocator: DIMM 0
\tBank Locator: P0 CHANNEL A
\tType: DDR5
\tSpeed: 5200 MT/s
\tManufacturer: Samsung
\tConfigured Memory Speed: 5200 MT/s

Handle 0x0013, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0011
\tTotal Width: Unknown
\tData Width: Unknown
\tSize: No Module Installed
\tForm Factor: SODIMM
\tLocator: DIMM 1
\tBank Locator: P0 CHANNEL B
\tType: Unknown
\tSpeed: Unknown
""",
    "dmidecode_system": """# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.5.0 present.

Handle 0x0001, DMI type 1, 27 bytes
System Information
\tManufacturer: LENOVO
\tProduct Name: 21HMCTO1WW
\tVersion: ThinkPad X1 Carbon Gen 11
\tFamily: ThinkPad X1 Carbon Gen 11
""",
}

SIMULATED_PROC_SYS_FILES: dict[str, str] = {
    "/proc/meminfo": """MemTotal:       16448000 kB
MemFree:         4016120 kB
MemAvailable:    8790464 kB
SwapTotal:       8388608 kB
SwapFree:        8178892 kB
""",
    "/sys/class/dmi/id/sys_vendor": "LENOVO\n",
    "/sys/class/dmi/id/product_name": "21HMCTO1WW\n",
    "/sys/class/dmi/id/product_version": "ThinkPad X1 Carbon Gen 11\n",
    "/sys/class/dmi/id/bios_version": "N3XET50W (1.25 )\n",
    "/sys/class/power_supply/BAT0/status": "Discharging\n",
    "/sys/class/power_supply/BAT0/capacity": "82\n",
    "/sys/class/power_supply/BAT0/cycle_count": "47\n",
    "/sys/class/power_supply/BAT0/energy_full": "53200000\n",
    "/sys/class/power_supply/BAT0/energy_full_design": "57000000\n",
}
