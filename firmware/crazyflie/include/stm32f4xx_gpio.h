/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's declarations of ST's standard peripheral library for the GPIO ports, in place of ST's header in the host
 * build: the library's names, types and values (the values
 * are RM0090's register encodings), as far as the 2026.08 CF2 object set uses them (probe B0). The functions are
 * bsp/stdperiph.c's. */
#ifndef RTB_STM32F4XX_GPIO_H
#define RTB_STM32F4XX_GPIO_H
#include "stm32f4xx.h"

typedef enum { GPIO_Mode_IN = 0x00, GPIO_Mode_OUT = 0x01, GPIO_Mode_AF = 0x02, GPIO_Mode_AN = 0x03 } GPIOMode_TypeDef;
typedef enum { GPIO_OType_PP = 0x00, GPIO_OType_OD = 0x01 } GPIOOType_TypeDef;
typedef enum {
    GPIO_Low_Speed = 0x00, GPIO_Medium_Speed = 0x01, GPIO_Fast_Speed = 0x02, GPIO_High_Speed = 0x03
} GPIOSpeed_TypeDef;
#define GPIO_Speed_2MHz GPIO_Low_Speed
#define GPIO_Speed_25MHz GPIO_Medium_Speed
#define GPIO_Speed_50MHz GPIO_Fast_Speed
#define GPIO_Speed_100MHz GPIO_High_Speed
typedef enum { GPIO_PuPd_NOPULL = 0x00, GPIO_PuPd_UP = 0x01, GPIO_PuPd_DOWN = 0x02 } GPIOPuPd_TypeDef;
typedef enum { Bit_RESET = 0, Bit_SET } BitAction;

typedef struct {
    uint32_t GPIO_Pin;
    GPIOMode_TypeDef GPIO_Mode;
    GPIOSpeed_TypeDef GPIO_Speed;
    GPIOOType_TypeDef GPIO_OType;
    GPIOPuPd_TypeDef GPIO_PuPd;
} GPIO_InitTypeDef;

#define GPIO_Pin_0 ((uint16_t)0x0001)
#define GPIO_Pin_1 ((uint16_t)0x0002)
#define GPIO_Pin_2 ((uint16_t)0x0004)
#define GPIO_Pin_3 ((uint16_t)0x0008)
#define GPIO_Pin_4 ((uint16_t)0x0010)
#define GPIO_Pin_5 ((uint16_t)0x0020)
#define GPIO_Pin_6 ((uint16_t)0x0040)
#define GPIO_Pin_7 ((uint16_t)0x0080)
#define GPIO_Pin_8 ((uint16_t)0x0100)
#define GPIO_Pin_9 ((uint16_t)0x0200)
#define GPIO_Pin_10 ((uint16_t)0x0400)
#define GPIO_Pin_11 ((uint16_t)0x0800)
#define GPIO_Pin_12 ((uint16_t)0x1000)
#define GPIO_Pin_13 ((uint16_t)0x2000)
#define GPIO_Pin_14 ((uint16_t)0x4000)
#define GPIO_Pin_15 ((uint16_t)0x8000)
#define GPIO_Pin_All ((uint16_t)0xFFFF)

#define GPIO_PinSource0 ((uint8_t)0x00)
#define GPIO_PinSource1 ((uint8_t)0x01)
#define GPIO_PinSource2 ((uint8_t)0x02)
#define GPIO_PinSource3 ((uint8_t)0x03)
#define GPIO_PinSource4 ((uint8_t)0x04)
#define GPIO_PinSource5 ((uint8_t)0x05)
#define GPIO_PinSource6 ((uint8_t)0x06)
#define GPIO_PinSource7 ((uint8_t)0x07)
#define GPIO_PinSource8 ((uint8_t)0x08)
#define GPIO_PinSource9 ((uint8_t)0x09)
#define GPIO_PinSource10 ((uint8_t)0x0A)
#define GPIO_PinSource11 ((uint8_t)0x0B)
#define GPIO_PinSource12 ((uint8_t)0x0C)
#define GPIO_PinSource13 ((uint8_t)0x0D)
#define GPIO_PinSource14 ((uint8_t)0x0E)
#define GPIO_PinSource15 ((uint8_t)0x0F)

/* Alternate functions (RM0090 8.3.2, AFRL/AFRH) */
#define GPIO_AF_TIM1 ((uint8_t)0x01)
#define GPIO_AF_TIM2 ((uint8_t)0x01)
#define GPIO_AF_TIM3 ((uint8_t)0x02)
#define GPIO_AF_TIM4 ((uint8_t)0x02)
#define GPIO_AF_TIM5 ((uint8_t)0x02)
#define GPIO_AF_TIM8 ((uint8_t)0x03)
#define GPIO_AF_TIM9 ((uint8_t)0x03)
#define GPIO_AF_TIM10 ((uint8_t)0x03)
#define GPIO_AF_TIM11 ((uint8_t)0x03)
#define GPIO_AF_I2C1 ((uint8_t)0x04)
#define GPIO_AF_I2C2 ((uint8_t)0x04)
#define GPIO_AF_I2C3 ((uint8_t)0x04)
#define GPIO_AF_SPI1 ((uint8_t)0x05)
#define GPIO_AF_SPI2 ((uint8_t)0x05)
#define GPIO_AF_SPI3 ((uint8_t)0x06)
#define GPIO_AF_USART1 ((uint8_t)0x07)
#define GPIO_AF_USART2 ((uint8_t)0x07)
#define GPIO_AF_USART3 ((uint8_t)0x07)
#define GPIO_AF_UART4 ((uint8_t)0x08)
#define GPIO_AF_UART5 ((uint8_t)0x08)
#define GPIO_AF_USART6 ((uint8_t)0x08)
#define GPIO_AF_TIM12 ((uint8_t)0x09)
#define GPIO_AF_TIM13 ((uint8_t)0x09)
#define GPIO_AF_TIM14 ((uint8_t)0x09)
#define GPIO_AF_OTG_FS ((uint8_t)0x0A)

void GPIO_DeInit(GPIO_TypeDef *GPIOx);
void GPIO_Init(GPIO_TypeDef *GPIOx, GPIO_InitTypeDef *GPIO_InitStruct);
void GPIO_StructInit(GPIO_InitTypeDef *GPIO_InitStruct);
uint8_t GPIO_ReadInputDataBit(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin);
uint16_t GPIO_ReadInputData(GPIO_TypeDef *GPIOx);
uint8_t GPIO_ReadOutputDataBit(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin);
uint16_t GPIO_ReadOutputData(GPIO_TypeDef *GPIOx);
void GPIO_SetBits(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin);
void GPIO_ResetBits(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin);
void GPIO_WriteBit(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin, BitAction BitVal);
void GPIO_Write(GPIO_TypeDef *GPIOx, uint16_t PortVal);
void GPIO_ToggleBits(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin);
void GPIO_PinAFConfig(GPIO_TypeDef *GPIOx, uint16_t GPIO_PinSource, uint8_t GPIO_AF);

#endif
