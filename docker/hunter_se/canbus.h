/* Where the Hunter SE's CAN bus is, for the two ends of it: canbus.c and chassis.cpp. */
#define CAN0_BUS "\0rtb/can0" /* an abstract address: the container's own network's, and gone with the chassis */
#define CAN0_INDEX 1000
#define CAN_RAW 1 /* linux/can/raw.h's, which clashes with nothing here */
