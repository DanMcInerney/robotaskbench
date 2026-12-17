# The launcher deck's driver as an out-of-tree build of Bitcraze's firmware (its docs/development/oot.md):
#
#     make CRAZYFLIE_BASE=FW cf2_defconfig && make CRAZYFLIE_BASE=FW
#
# FW is Bitcraze's checkout, which the build leaves untouched: its output goes in this directory's build/ (oot.mk's
# KBUILD_OUTPUT). firmware/crazyflie/build.sh builds a copy of this directory, outside RTB's tree.
CRAZYFLIE_BASE ?= $(error set CRAZYFLIE_BASE to Bitcraze's checkout)
OOT := $(CURDIR)
include $(CRAZYFLIE_BASE)/tools/make/oot.mk
