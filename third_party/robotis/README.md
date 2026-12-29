# ROBOTIS's control tables, as the TurtleBot3's programs and ROBOTIS's SDK declare them, and its SDK's client

Sixteen files, unmodified. `dynamixel_sdk/` is the part of DynamixelSDK's Python client that builds, sends and reads
packets: `tests/test_xservo.py` drives ALOHA's and Stretch 3's servos with it. Its serial port, bulk reads and package
file are left out, and the tests give it their own port. The `.model` files are DynamixelSDK's control tables:
`tests/test_dynamixel.py` checks that each of RTB's servos (`rtb/kits/xseries.py`) has its items where they have them. The
XC430's table is the XL430's, byte for byte. `turtlebot3.cpp`, `control_table.hpp` and `actuator.cpp` are the OpenCR
firmware's table, the node's copy of it, and that of Dynamixel2Arduino, the library the firmware drives its wheels with, at
the commits the firmware's build fetches (`tests/test_turtlebot3_firmware.py`).

| File | Repository, tag (commit) | Path there | sha256 |
| --- | --- | --- | --- |
| `turtlebot3.cpp` | [ROBOTIS-GIT/OpenCR](https://github.com/ROBOTIS-GIT/OpenCR) `1.5.2` (`b913ecf`) | `arduino/opencr_arduino/opencr/libraries/turtlebot3_ros2/src/turtlebot3/turtlebot3.cpp` | `50ecafe122fa4dbcdf1cc1434cbafceadd7f3fe521db922137f956606c0efee0` |
| `control_table.hpp` | [ROBOTIS-GIT/turtlebot3](https://github.com/ROBOTIS-GIT/turtlebot3) `2.3.7` (`fc817ce`) | `turtlebot3_node/include/turtlebot3_node/control_table.hpp` | `582f3fa1888e206a20c28dd5cc255645b566ebe8548057317c598e0eb61e5aee` |
| `actuator.cpp` | [ROBOTIS-GIT/Dynamixel2Arduino](https://github.com/ROBOTIS-GIT/Dynamixel2Arduino) `0.6.2` (`3a54c46`) | `src/actuator.cpp` | `3b4e550eb8f273a39c8ad4579c2e1e31392cc0b23f85ec9ea6aee10fe3835cda` |
| `xl430_w250.model` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `control_table/xl430_w250.model` | `57c19adf439a3e8360e5fd8002d26e728f579d065746933174d0b228e6663484` |
| `xl330_m288.model` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `control_table/xl330_m288.model` | `6af92564079c6b7a04f08bf4e2d7f6fcf4d487343a5ba8a9064109379398b699` |
| `xl330_m288_fw52.model` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `control_table/xl330_m288_fw52.model` | `e1a3c671e80e8030da5c65df5c454a3917bba3ffdf550c9b785285423853cf06` |
| `xm540_w270.model` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `control_table/xm540_w270.model` | `ef3058cd32ea0796fe9e1a7bbca197d2fbc700a6fd22109d427b9d6f77746b25` |
| `xm430_w350.model` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `control_table/xm430_w350.model` | `c00654848797c212d42fa8ffeb9e99e5afa6289aaee3f814d3ab2bf2c646baa8` |
| `xc430_w240.model` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `control_table/xc430_w240.model` | `57c19adf439a3e8360e5fd8002d26e728f579d065746933174d0b228e6663484` |
| `dynamixel.model` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `control_table/dynamixel.model` | `758dca66c04e321f5d614ebed5307d5936f57e9a749e728439f2737f7b66cfd5` |
| `dynamixel_sdk/group_sync_read.py` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `python/src/dynamixel_sdk/group_sync_read.py` | `8802b859e2b8fdf1cbc2b157f42234cd616a12c1b763793c3addbd4f6ef9420f` |
| `dynamixel_sdk/group_sync_write.py` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `python/src/dynamixel_sdk/group_sync_write.py` | `837b1b103bff4822331f771869eef7fdd7a767d5077d5514958dd495a19ffdcd` |
| `dynamixel_sdk/packet_handler.py` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `python/src/dynamixel_sdk/packet_handler.py` | `8ba41cbd2f3c7e701ae86b0b26b7f676fa46e5256bce3944591e6e9e8b65a8e4` |
| `dynamixel_sdk/protocol1_packet_handler.py` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `python/src/dynamixel_sdk/protocol1_packet_handler.py` | `98f98563c4531f791f4e473fe810b28d1def926f58762b308ff623b9dc2061fb` |
| `dynamixel_sdk/protocol2_packet_handler.py` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `python/src/dynamixel_sdk/protocol2_packet_handler.py` | `b67d515ec5c89c73ac9096e463253e1fb4e95f47f7a67bb598c709921ef97f3d` |
| `dynamixel_sdk/robotis_def.py` | [ROBOTIS-GIT/DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK) `4.0.3` (`f03fbcf`) | `python/src/dynamixel_sdk/robotis_def.py` | `8b5b751973ff54ee4c039440bc7501e0ad2ffaf313387d7fad548ced0a24fa1a` |

These are the design's pins: OpenCR 1.5.2 with Dynamixel2Arduino 0.6.2 is the source of the firmware ROBOTIS
flashes (ROS2 f/w 0.2.1), and turtlebot3 2.3.7 is the node's release (§3.1). OpenCR 1.5.3's `turtlebot3.cpp` is the
same file. Each file keeps its bytes as published (CRLF line ends in two of them; `.gitattributes` keeps them so),
so their sha256s are the upstream blobs'. DynamixelSDK 4.0.3 is the release tag of ROBOTIS's SDK. Its `.model` files
are LF (`.gitattributes` keeps them so too). The `_fw52` file is, by its name, the XL330-M288's table up to firmware 52,
whose indirect area has 20 entries (the e-Manual: 28 from v53); nothing in the SDK's code picks between it and the
plain one.

All four repositories are Apache-2.0; `LICENSE` is the licence's text as Dynamixel2Arduino 0.6.2 carries it
(DynamixelSDK's copy differs only in its appendix's placeholder brackets). None has a NOTICE file. `actuator.cpp` and
the `.model` files have no header of their own and are under their repositories' licence.

The test reads only these copies, so it checks the pins above, not whatever the images build: a new pin is
checked once its file here is replaced. When the OpenCR's builder stage (the design's PR T4a) and the node's image
stage (PR T3) pin these sources, a fast-tier check that the pins above equal the stages' Dockerfile ARGs keeps the
two from drifting (the design's §9); or the test moves to reading the stages and this folder goes.
