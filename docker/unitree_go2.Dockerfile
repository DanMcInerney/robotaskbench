# The computer in a Unitree Go2 on the real-time host. Unitree publishes no source for the robot's own programs, so what
# runs is RTB's, on Unitree's SDK (unitree_sdk2, pinned by commit and hash): its library, its messages and its service base.
#
# - go2_board (docker/unitree_go2/board.cpp, with the legs' controller, legs.hpp), RTB's: the services, the state topics,
#   the motors, the lidar and the walk.
# - go2_drive (docker/unitree_go2/drive.cpp), RTB's: calls Unitree's SportClient; the run's own driving where no solver is.
# - the SDK's own examples for the Go2, unedited: the programs the drop-in gate runs (tests/test_drop_in.py).
#
# The SDK's stage is the G1's (docker/unitree_g1.Dockerfile), whose base holds the SDK's results and not the SDK, so nothing can
# be compiled above it. A build can be given the file from a folder (`docker build --build-context unitree=DIR`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM scratch AS unitree
ADD --checksum=sha256:408d5f073238667bc610f1198bf5b6490037b2bc20ee282ce5fa189241dcca27 \
    https://github.com/unitreerobotics/unitree_sdk2/archive/be1afa825809fab7b0f1ebd42db6c25a6e080cdb.tar.gz /sdk.tar.gz

FROM ${ROS_BASE} AS build
COPY --from=unitree /sdk.tar.gz /
RUN mkdir -p /src/sdk && tar xzf /sdk.tar.gz -C /src/sdk --strip-components 1
RUN cmake -S /src/sdk -B /build/sdk -DBUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release && cmake --install /build/sdk && ldconfig
COPY docker/unitree_go2/board.cpp docker/unitree_go2/legs.hpp docker/unitree_go2/drive.cpp rtb/hosts/realtime/rtdev.c /src/
RUN set -eu; mkdir -p /out/usr/local/bin /out/usr/local/lib /out/opt/rtb/realtime /out/usr/share/doc/unitree_sdk2; \
    links="-isystem /usr/include/eigen3 -I/usr/local/include -I/usr/local/include/ddscxx -L/usr/local/lib"; \
    libs="-lunitree_sdk2 -lddsc -lddscxx -lpthread -lrt"; \
    for program in board drive; do g++ -std=c++17 -O2 -Wall -o /out/usr/local/bin/go2_$program /src/$program.cpp $links $libs; done; \
    for example in go2_stand_example go2_sport_client go2_video_client; do \
        g++ -std=c++17 -O2 -o /out/usr/local/bin/$example /src/sdk/example/go2/$example.cpp $links $libs; \
    done; \
    gcc -O2 -Wall -Wextra -shared -fPIC -o /out/opt/rtb/realtime/rtdev.so /src/rtdev.c -ldl -lpthread; \
    cp -P /usr/local/lib/libddsc*.so* /out/usr/local/lib/; cp /src/sdk/LICENSE /out/usr/share/doc/unitree_sdk2/

FROM ${ROS_BASE}
COPY --from=build /out /
RUN set -eu; ldconfig; usermod -l unitree -d /home/unitree -m ubuntu; groupmod -n unitree ubuntu; \
    if ldd /usr/local/bin/go2_* | grep 'not found'; then exit 1; fi
