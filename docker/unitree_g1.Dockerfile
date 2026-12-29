# The Unitree G1's own computers on the real-time host: Unitree's balance and walk, unmodified, and beside it RTB's
# stand-ins for what Unitree publishes no source of.
#
# - g1_ctrl, Unitree's whole-body controller (unifolm-decoupled-wbt, deploy/robots/g1_29dof), built by its own
#   CMakeLists.txt on Unitree's SDK (unitree_sdk2), both pinned by commit and hash. Its policies are the ones in it.
# - g1_loco_client_example, the SDK's own example client, which the boot uses to stand the robot up as an owner would,
#   and g1_dex3_example, its example for the hands: the programs the drop-in gate runs (tests/test_drop_in.py).
# - g1_board (docker/unitree_g1/board.cpp), RTB's: the motor board, the hands, the "sport" service and the odometry.
# - g1_drive (docker/unitree_g1/drive.cpp), RTB's: its own driving, started only on a run with no solver.
# - anycpu.so (docker/unitree_g1/anycpu.c), RTB's: g1_ctrl's CPU 0, which a trial may not have.
# - Intel's camera node's stand-in is the tree's layer's (rtb/kits/realsense_feed.py), on the base's rclpy.
#
# `unitree` and `boost` are stages of their own so that a build can be given their files from a folder in place of the
# download (`docker build --build-context unitree=DIR --build-context boost=DIR`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM scratch AS unitree
ADD --checksum=sha256:408d5f073238667bc610f1198bf5b6490037b2bc20ee282ce5fa189241dcca27 \
    https://github.com/unitreerobotics/unitree_sdk2/archive/be1afa825809fab7b0f1ebd42db6c25a6e080cdb.tar.gz /sdk.tar.gz
ADD --checksum=sha256:0941c478f68e343e5a14d2983a8639c80deca51b5263e4cef844c0b2b38873a3 \
    https://github.com/unitreerobotics/unifolm-decoupled-wbt/archive/f52d2842bf04096f1f071c135e820daf7de52c28.tar.gz /wbt.tar.gz

FROM ${ROS_BASE} AS boost
RUN apt-get update && cd / && mkdir debs && cd debs \
    && apt-get download libboost1.83-dev libboost-program-options1.83.0 libboost-program-options1.83-dev libboost-program-options-dev

FROM ${ROS_BASE} AS build
COPY --from=boost /debs /debs
RUN dpkg -i /debs/libboost*.deb
COPY --from=unitree /sdk.tar.gz /wbt.tar.gz /
RUN mkdir -p /src/sdk /src/wbt && tar xzf /sdk.tar.gz -C /src/sdk --strip-components 1 \
    && tar xzf /wbt.tar.gz -C /src/wbt --strip-components 1
RUN cmake -S /src/sdk -B /build/sdk -DBUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release && cmake --install /build/sdk && ldconfig
RUN cmake -S /src/wbt/deploy/robots/g1_29dof -B /src/wbt/deploy/robots/g1_29dof/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /src/wbt/deploy/robots/g1_29dof/build -j 6
COPY docker/unitree_g1/board.cpp docker/unitree_g1/drive.cpp docker/unitree_g1/anycpu.c rtb/hosts/realtime/rtdev.c /src/
RUN set -eu; \
    links="-I/usr/include/eigen3 -I/usr/local/include -I/usr/local/include/ddscxx -L/usr/local/lib"; \
    libs="-lunitree_sdk2 -lddsc -lddscxx -lpthread -lrt"; \
    g++ -std=c++17 -O2 -Wall -o /usr/local/bin/g1_board /src/board.cpp $links $libs; \
    g++ -std=c++17 -O2 -Wall -o /usr/local/bin/g1_drive -I/src/wbt/deploy/include /src/drive.cpp $links $libs; \
    for example in high_level/g1_loco_client_example dex3/g1_dex3_example; do \
        g++ -std=c++17 -O2 -o /usr/local/bin/${example#*/} /src/sdk/example/g1/$example.cpp $links $libs; \
    done; \
    gcc -O2 -Wall -Wextra -shared -fPIC -o /src/anycpu.so /src/anycpu.c; \
    gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread
# What runs, where its own paths expect it: g1_ctrl finds its config beside its build, and the ONNX Runtime by its rpath
RUN set -eu; cd /src/wbt/deploy; out=/out/opt/unitree/deploy; \
    mkdir -p $out/robots/g1_29dof/build $out/thirdparty /out/usr/local/lib /out/usr/local/bin /out/opt/rtb/realtime /out/usr/lib; \
    cp -r robots/g1_29dof/config $out/robots/g1_29dof/; cp robots/g1_29dof/build/g1_ctrl $out/robots/g1_29dof/build/; \
    mkdir -p "$out/thirdparty/onnxruntime-linux-$(uname -m | sed s/x86_64/x64/)-1.22.0"; \
    cp -r "thirdparty/onnxruntime-linux-$(uname -m | sed s/x86_64/x64/)-1.22.0/lib" \
        "$out/thirdparty/onnxruntime-linux-$(uname -m | sed s/x86_64/x64/)-1.22.0/"; \
    cp /src/wbt/LICENSE $out/; cp /src/sdk/LICENSE $out/LICENSE.unitree_sdk2; \
    cp -P /usr/local/lib/libddsc*.so* /out/usr/local/lib/; \
    cp -P "/usr/lib/$(uname -m)-linux-gnu/libboost_program_options.so.1.83.0" /out/usr/local/lib/; \
    cp /usr/local/bin/g1_* /out/usr/local/bin/; cp /src/rtdev.so /out/opt/rtb/realtime/; cp /src/anycpu.so /out/usr/local/lib/

FROM ${ROS_BASE}
COPY --from=build /out /
RUN set -eu; ldconfig; usermod -l unitree -d /home/unitree -m ubuntu; groupmod -n unitree ubuntu; \
    if ldd /usr/local/bin/g1_* /opt/unitree/deploy/robots/g1_29dof/build/g1_ctrl \
        | grep 'not found'; then exit 1; fi; \
    bash -c '. /opt/ros/jazzy/setup.bash && PYTHONDONTWRITEBYTECODE=1 python3 -c "import numpy, rclpy, sensor_msgs.msg, std_msgs.msg"'
