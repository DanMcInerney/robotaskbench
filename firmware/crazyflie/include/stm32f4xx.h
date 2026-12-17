/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's device header for the STM32F405 (the Crazyflie 2.1+'s MCU), in place of ST's stm32f4xx.h in the host build. Written from ST's reference manual RM0090 (memory map,
 * vector table, register maps): the names, struct layouts, base addresses and IRQ numbers are the chip's, so that
 * Bitcraze's code compiles and computes the same addresses as on the drone. The peripheral pointers keep their real
 * addresses, which nothing maps on the host: a stray register access faults, and the struct field audit
 * (-DRTB_AUDIT_REGISTERS) names every one at compile time. tools/layoutparity.py checks every type kept code uses
 * (struct layouts, enum sizes and values) against ST's own header in the ARM reference build, from the two builds'
 * DWARF; B0 found all equal. The #define constants are not covered by it.
 *
 * Only what the 2026.08 CF2 object set uses is declared (probe B0, tools/surface.py), with the rest of each family
 * where that is clearer (all sixteen GPIO pins, every IRQ number). */
#ifndef RTB_STM32F4XX_H
#define RTB_STM32F4XX_H

#include <stdint.h>

#if !defined(STM32F40_41xxx)
#error "RTB's stm32f4xx.h describes the STM32F405 only: build with -DSTM32F40_41xxx"
#endif
#ifndef STM32F4XX
#define STM32F4XX
#endif
#ifndef HSE_VALUE
#define HSE_VALUE ((uint32_t)8000000)
#endif
#define HSI_VALUE ((uint32_t)16000000)

/* Cortex-M4 configuration, for core_cm4.h */
#define __CM4_REV 0x0001U
#define __MPU_PRESENT 1U
#define __NVIC_PRIO_BITS 4U
#define __Vendor_SysTickConfig 0U
#ifndef __FPU_PRESENT
#define __FPU_PRESENT 1U
#endif

/* Exception and interrupt numbers (RM0090 table 61). Negative: the core's exceptions; 0 and up: the NVIC's lines. */
typedef enum IRQn {
    NonMaskableInt_IRQn = -14, MemoryManagement_IRQn = -12, BusFault_IRQn = -11, UsageFault_IRQn = -10,
    SVCall_IRQn = -5, DebugMonitor_IRQn = -4, PendSV_IRQn = -2, SysTick_IRQn = -1,
    WWDG_IRQn = 0, PVD_IRQn = 1, TAMP_STAMP_IRQn = 2, RTC_WKUP_IRQn = 3, FLASH_IRQn = 4, RCC_IRQn = 5,
    EXTI0_IRQn = 6, EXTI1_IRQn = 7, EXTI2_IRQn = 8, EXTI3_IRQn = 9, EXTI4_IRQn = 10,
    DMA1_Stream0_IRQn = 11, DMA1_Stream1_IRQn = 12, DMA1_Stream2_IRQn = 13, DMA1_Stream3_IRQn = 14,
    DMA1_Stream4_IRQn = 15, DMA1_Stream5_IRQn = 16, DMA1_Stream6_IRQn = 17, ADC_IRQn = 18,
    CAN1_TX_IRQn = 19, CAN1_RX0_IRQn = 20, CAN1_RX1_IRQn = 21, CAN1_SCE_IRQn = 22, EXTI9_5_IRQn = 23,
    TIM1_BRK_TIM9_IRQn = 24, TIM1_UP_TIM10_IRQn = 25, TIM1_TRG_COM_TIM11_IRQn = 26, TIM1_CC_IRQn = 27,
    TIM2_IRQn = 28, TIM3_IRQn = 29, TIM4_IRQn = 30, I2C1_EV_IRQn = 31, I2C1_ER_IRQn = 32, I2C2_EV_IRQn = 33,
    I2C2_ER_IRQn = 34, SPI1_IRQn = 35, SPI2_IRQn = 36, USART1_IRQn = 37, USART2_IRQn = 38, USART3_IRQn = 39,
    EXTI15_10_IRQn = 40, RTC_Alarm_IRQn = 41, OTG_FS_WKUP_IRQn = 42, TIM8_BRK_TIM12_IRQn = 43,
    TIM8_UP_TIM13_IRQn = 44, TIM8_TRG_COM_TIM14_IRQn = 45, TIM8_CC_IRQn = 46, DMA1_Stream7_IRQn = 47,
    FSMC_IRQn = 48, SDIO_IRQn = 49, TIM5_IRQn = 50, SPI3_IRQn = 51, UART4_IRQn = 52, UART5_IRQn = 53,
    TIM6_DAC_IRQn = 54, TIM7_IRQn = 55, DMA2_Stream0_IRQn = 56, DMA2_Stream1_IRQn = 57, DMA2_Stream2_IRQn = 58,
    DMA2_Stream3_IRQn = 59, DMA2_Stream4_IRQn = 60, ETH_IRQn = 61, ETH_WKUP_IRQn = 62, CAN2_TX_IRQn = 63,
    CAN2_RX0_IRQn = 64, CAN2_RX1_IRQn = 65, CAN2_SCE_IRQn = 66, OTG_FS_IRQn = 67, DMA2_Stream5_IRQn = 68,
    DMA2_Stream6_IRQn = 69, DMA2_Stream7_IRQn = 70, USART6_IRQn = 71, I2C3_EV_IRQn = 72, I2C3_ER_IRQn = 73,
    OTG_HS_EP1_OUT_IRQn = 74, OTG_HS_EP1_IN_IRQn = 75, OTG_HS_WKUP_IRQn = 76, OTG_HS_IRQn = 77, DCMI_IRQn = 78,
    CRYP_IRQn = 79 /* as ST's header gives it for STM32F40_41xxx; the F405 has no CRYP */, HASH_RNG_IRQn = 80, FPU_IRQn = 81
} IRQn_Type;
#define RTB_IRQ_LINES 82 /* NVIC lines 0..81 */

#include "core_cm4.h"
#include "system_stm32f4xx.h"

/* The library's legacy integer names */
typedef int32_t s32;
typedef int16_t s16;
typedef int8_t s8;
typedef const int32_t sc32;
typedef const int16_t sc16;
typedef const int8_t sc8;
typedef __IO int32_t vs32;
typedef __IO int16_t vs16;
typedef __IO int8_t vs8;
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;
typedef const uint32_t uc32;
typedef const uint16_t uc16;
typedef const uint8_t uc8;
typedef __IO uint32_t vu32;
typedef __IO uint16_t vu16;
typedef __IO uint8_t vu8;

typedef enum { RESET = 0, SET = !RESET } FlagStatus, ITStatus;
typedef enum { DISABLE = 0, ENABLE = !DISABLE } FunctionalState;
#define IS_FUNCTIONAL_STATE(STATE) (((STATE) == DISABLE) || ((STATE) == ENABLE))
typedef enum { ERROR = 0, SUCCESS = !ERROR } ErrorStatus;

/* Register fields. Under -DRTB_AUDIT_REGISTERS every peripheral register is marked deprecated, so that the compiler
 * names each use of one in kept code (probe B0's audit); the normal build leaves them plain. */
#ifdef RTB_AUDIT_REGISTERS
#define __RTB_REG __attribute__((deprecated("an STM32 peripheral register")))
#else
#define __RTB_REG
#endif

/* Peripheral register maps (RM0090 chapter by chapter). Gaps are named RESERVEDn, as the library names them. */
typedef struct {
    __IO uint32_t SR __RTB_REG, CR1 __RTB_REG, CR2 __RTB_REG, SMPR1 __RTB_REG, SMPR2 __RTB_REG;
    __IO uint32_t JOFR1 __RTB_REG, JOFR2 __RTB_REG, JOFR3 __RTB_REG, JOFR4 __RTB_REG, HTR __RTB_REG, LTR __RTB_REG;
    __IO uint32_t SQR1 __RTB_REG, SQR2 __RTB_REG, SQR3 __RTB_REG, JSQR __RTB_REG;
    __IO uint32_t JDR1 __RTB_REG, JDR2 __RTB_REG, JDR3 __RTB_REG, JDR4 __RTB_REG, DR __RTB_REG;
} ADC_TypeDef;

typedef struct {
    __IO uint32_t CSR __RTB_REG, CCR __RTB_REG, CDR __RTB_REG;
} ADC_Common_TypeDef;

typedef struct {
    __IO uint32_t DR __RTB_REG;
    __IO uint8_t IDR __RTB_REG;
    uint8_t RESERVED0;
    uint16_t RESERVED1;
    __IO uint32_t CR __RTB_REG;
} CRC_TypeDef;

typedef struct {
    __IO uint32_t IDCODE __RTB_REG, CR __RTB_REG, APB1FZ __RTB_REG, APB2FZ __RTB_REG;
} DBGMCU_TypeDef;

typedef struct {
    __IO uint32_t CR __RTB_REG, NDTR __RTB_REG, PAR __RTB_REG, M0AR __RTB_REG, M1AR __RTB_REG, FCR __RTB_REG;
} DMA_Stream_TypeDef;

typedef struct {
    __IO uint32_t LISR __RTB_REG, HISR __RTB_REG, LIFCR __RTB_REG, HIFCR __RTB_REG;
} DMA_TypeDef;

typedef struct {
    __IO uint32_t IMR __RTB_REG, EMR __RTB_REG, RTSR __RTB_REG, FTSR __RTB_REG, SWIER __RTB_REG, PR __RTB_REG;
} EXTI_TypeDef;

typedef struct {
    __IO uint32_t ACR __RTB_REG, KEYR __RTB_REG, OPTKEYR __RTB_REG, SR __RTB_REG, CR __RTB_REG, OPTCR __RTB_REG;
    __IO uint32_t OPTCR1 __RTB_REG;
} FLASH_TypeDef;

typedef struct {
    __IO uint32_t MODER __RTB_REG, OTYPER __RTB_REG, OSPEEDR __RTB_REG, PUPDR __RTB_REG, IDR __RTB_REG;
    __IO uint32_t ODR __RTB_REG;
    __IO uint16_t BSRRL __RTB_REG; /* BSRR's set half */
    __IO uint16_t BSRRH __RTB_REG; /* BSRR's reset half */
    __IO uint32_t LCKR __RTB_REG;
    __IO uint32_t AFR[2] __RTB_REG;
} GPIO_TypeDef;

typedef struct {
    __IO uint32_t MEMRMP __RTB_REG, PMC __RTB_REG, EXTICR[4] __RTB_REG;
    uint32_t RESERVED[2];
    __IO uint32_t CMPCR __RTB_REG;
} SYSCFG_TypeDef;

typedef struct {
    __IO uint16_t CR1 __RTB_REG; uint16_t RESERVED0;
    __IO uint16_t CR2 __RTB_REG; uint16_t RESERVED1;
    __IO uint16_t OAR1 __RTB_REG; uint16_t RESERVED2;
    __IO uint16_t OAR2 __RTB_REG; uint16_t RESERVED3;
    __IO uint16_t DR __RTB_REG; uint16_t RESERVED4;
    __IO uint16_t SR1 __RTB_REG; uint16_t RESERVED5;
    __IO uint16_t SR2 __RTB_REG; uint16_t RESERVED6;
    __IO uint16_t CCR __RTB_REG; uint16_t RESERVED7;
    __IO uint16_t TRISE __RTB_REG; uint16_t RESERVED8;
    __IO uint16_t FLTR __RTB_REG; uint16_t RESERVED9;
} I2C_TypeDef;

typedef struct {
    __IO uint32_t KR __RTB_REG, PR __RTB_REG, RLR __RTB_REG, SR __RTB_REG;
} IWDG_TypeDef;

typedef struct {
    __IO uint32_t CR __RTB_REG, CSR __RTB_REG;
} PWR_TypeDef;

typedef struct {
    __IO uint32_t CR __RTB_REG, PLLCFGR __RTB_REG, CFGR __RTB_REG, CIR __RTB_REG;
    __IO uint32_t AHB1RSTR __RTB_REG, AHB2RSTR __RTB_REG, AHB3RSTR __RTB_REG;
    uint32_t RESERVED0;
    __IO uint32_t APB1RSTR __RTB_REG, APB2RSTR __RTB_REG;
    uint32_t RESERVED1[2];
    __IO uint32_t AHB1ENR __RTB_REG, AHB2ENR __RTB_REG, AHB3ENR __RTB_REG;
    uint32_t RESERVED2;
    __IO uint32_t APB1ENR __RTB_REG, APB2ENR __RTB_REG;
    uint32_t RESERVED3[2];
    __IO uint32_t AHB1LPENR __RTB_REG, AHB2LPENR __RTB_REG, AHB3LPENR __RTB_REG;
    uint32_t RESERVED4;
    __IO uint32_t APB1LPENR __RTB_REG, APB2LPENR __RTB_REG;
    uint32_t RESERVED5[2];
    __IO uint32_t BDCR __RTB_REG, CSR __RTB_REG;
    uint32_t RESERVED6[2];
    __IO uint32_t SSCGR __RTB_REG, PLLI2SCFGR __RTB_REG, PLLSAICFGR __RTB_REG, DCKCFGR __RTB_REG;
    __IO uint32_t CKGATENR __RTB_REG, DCKCFGR2 __RTB_REG;
} RCC_TypeDef;

typedef struct {
    __IO uint16_t CR1 __RTB_REG; uint16_t RESERVED0;
    __IO uint16_t CR2 __RTB_REG; uint16_t RESERVED1;
    __IO uint16_t SR __RTB_REG; uint16_t RESERVED2;
    __IO uint16_t DR __RTB_REG; uint16_t RESERVED3;
    __IO uint16_t CRCPR __RTB_REG; uint16_t RESERVED4;
    __IO uint16_t RXCRCR __RTB_REG; uint16_t RESERVED5;
    __IO uint16_t TXCRCR __RTB_REG; uint16_t RESERVED6;
    __IO uint16_t I2SCFGR __RTB_REG; uint16_t RESERVED7;
    __IO uint16_t I2SPR __RTB_REG; uint16_t RESERVED8;
} SPI_TypeDef;

typedef struct {
    __IO uint16_t CR1 __RTB_REG; uint16_t RESERVED0;
    __IO uint16_t CR2 __RTB_REG; uint16_t RESERVED1;
    __IO uint16_t SMCR __RTB_REG; uint16_t RESERVED2;
    __IO uint16_t DIER __RTB_REG; uint16_t RESERVED3;
    __IO uint16_t SR __RTB_REG; uint16_t RESERVED4;
    __IO uint16_t EGR __RTB_REG; uint16_t RESERVED5;
    __IO uint16_t CCMR1 __RTB_REG; uint16_t RESERVED6;
    __IO uint16_t CCMR2 __RTB_REG; uint16_t RESERVED7;
    __IO uint16_t CCER __RTB_REG; uint16_t RESERVED8;
    __IO uint32_t CNT __RTB_REG;
    __IO uint16_t PSC __RTB_REG; uint16_t RESERVED9;
    __IO uint32_t ARR __RTB_REG;
    __IO uint16_t RCR __RTB_REG; uint16_t RESERVED10;
    __IO uint32_t CCR1 __RTB_REG, CCR2 __RTB_REG, CCR3 __RTB_REG, CCR4 __RTB_REG;
    __IO uint16_t BDTR __RTB_REG; uint16_t RESERVED11;
    __IO uint16_t DCR __RTB_REG; uint16_t RESERVED12;
    __IO uint16_t DMAR __RTB_REG; uint16_t RESERVED13;
    __IO uint16_t OR __RTB_REG; uint16_t RESERVED14;
} TIM_TypeDef;

typedef struct {
    __IO uint16_t SR __RTB_REG; uint16_t RESERVED0;
    __IO uint16_t DR __RTB_REG; uint16_t RESERVED1;
    __IO uint16_t BRR __RTB_REG; uint16_t RESERVED2;
    __IO uint16_t CR1 __RTB_REG; uint16_t RESERVED3;
    __IO uint16_t CR2 __RTB_REG; uint16_t RESERVED4;
    __IO uint16_t CR3 __RTB_REG; uint16_t RESERVED5;
    __IO uint16_t GTPR __RTB_REG; uint16_t RESERVED6;
} USART_TypeDef;

typedef struct {
    __IO uint32_t CR __RTB_REG, CFR __RTB_REG, SR __RTB_REG;
} WWDG_TypeDef;

/* Memory map (RM0090 table 1) */
#define FLASH_BASE ((uint32_t)0x08000000)
#define CCMDATARAM_BASE ((uint32_t)0x10000000)
#define SRAM1_BASE ((uint32_t)0x20000000)
#define SRAM2_BASE ((uint32_t)0x2001C000)
#define PERIPH_BASE ((uint32_t)0x40000000)
#define BKPSRAM_BASE ((uint32_t)0x40024000)
#define SRAM_BASE SRAM1_BASE

#define APB1PERIPH_BASE PERIPH_BASE
#define APB2PERIPH_BASE (PERIPH_BASE + 0x00010000)
#define AHB1PERIPH_BASE (PERIPH_BASE + 0x00020000)
#define AHB2PERIPH_BASE (PERIPH_BASE + 0x10000000)

#define TIM2_BASE (APB1PERIPH_BASE + 0x0000)
#define TIM3_BASE (APB1PERIPH_BASE + 0x0400)
#define TIM4_BASE (APB1PERIPH_BASE + 0x0800)
#define TIM5_BASE (APB1PERIPH_BASE + 0x0C00)
#define TIM6_BASE (APB1PERIPH_BASE + 0x1000)
#define TIM7_BASE (APB1PERIPH_BASE + 0x1400)
#define TIM12_BASE (APB1PERIPH_BASE + 0x1800)
#define TIM13_BASE (APB1PERIPH_BASE + 0x1C00)
#define TIM14_BASE (APB1PERIPH_BASE + 0x2000)
#define RTC_BASE (APB1PERIPH_BASE + 0x2800)
#define WWDG_BASE (APB1PERIPH_BASE + 0x2C00)
#define IWDG_BASE (APB1PERIPH_BASE + 0x3000)
#define SPI2_BASE (APB1PERIPH_BASE + 0x3800)
#define SPI3_BASE (APB1PERIPH_BASE + 0x3C00)
#define USART2_BASE (APB1PERIPH_BASE + 0x4400)
#define USART3_BASE (APB1PERIPH_BASE + 0x4800)
#define UART4_BASE (APB1PERIPH_BASE + 0x4C00)
#define UART5_BASE (APB1PERIPH_BASE + 0x5000)
#define I2C1_BASE (APB1PERIPH_BASE + 0x5400)
#define I2C2_BASE (APB1PERIPH_BASE + 0x5800)
#define I2C3_BASE (APB1PERIPH_BASE + 0x5C00)
#define PWR_BASE (APB1PERIPH_BASE + 0x7000)

#define TIM1_BASE (APB2PERIPH_BASE + 0x0000)
#define TIM8_BASE (APB2PERIPH_BASE + 0x0400)
#define USART1_BASE (APB2PERIPH_BASE + 0x1000)
#define USART6_BASE (APB2PERIPH_BASE + 0x1400)
#define ADC1_BASE (APB2PERIPH_BASE + 0x2000)
#define ADC2_BASE (APB2PERIPH_BASE + 0x2100)
#define ADC3_BASE (APB2PERIPH_BASE + 0x2200)
#define ADC_BASE (APB2PERIPH_BASE + 0x2300)
#define SDIO_BASE (APB2PERIPH_BASE + 0x2C00)
#define SPI1_BASE (APB2PERIPH_BASE + 0x3000)
#define SYSCFG_BASE (APB2PERIPH_BASE + 0x3800)
#define EXTI_BASE (APB2PERIPH_BASE + 0x3C00)
#define TIM9_BASE (APB2PERIPH_BASE + 0x4000)
#define TIM10_BASE (APB2PERIPH_BASE + 0x4400)
#define TIM11_BASE (APB2PERIPH_BASE + 0x4800)

#define GPIOA_BASE (AHB1PERIPH_BASE + 0x0000)
#define GPIOB_BASE (AHB1PERIPH_BASE + 0x0400)
#define GPIOC_BASE (AHB1PERIPH_BASE + 0x0800)
#define GPIOD_BASE (AHB1PERIPH_BASE + 0x0C00)
#define GPIOE_BASE (AHB1PERIPH_BASE + 0x1000)
#define GPIOF_BASE (AHB1PERIPH_BASE + 0x1400)
#define GPIOG_BASE (AHB1PERIPH_BASE + 0x1800)
#define GPIOH_BASE (AHB1PERIPH_BASE + 0x1C00)
#define GPIOI_BASE (AHB1PERIPH_BASE + 0x2000)
#define CRC_BASE (AHB1PERIPH_BASE + 0x3000)
#define RCC_BASE (AHB1PERIPH_BASE + 0x3800)
#define FLASH_R_BASE (AHB1PERIPH_BASE + 0x3C00)
#define DMA1_BASE (AHB1PERIPH_BASE + 0x6000)
#define DMA1_Stream0_BASE (DMA1_BASE + 0x010)
#define DMA1_Stream1_BASE (DMA1_BASE + 0x028)
#define DMA1_Stream2_BASE (DMA1_BASE + 0x040)
#define DMA1_Stream3_BASE (DMA1_BASE + 0x058)
#define DMA1_Stream4_BASE (DMA1_BASE + 0x070)
#define DMA1_Stream5_BASE (DMA1_BASE + 0x088)
#define DMA1_Stream6_BASE (DMA1_BASE + 0x0A0)
#define DMA1_Stream7_BASE (DMA1_BASE + 0x0B8)
#define DMA2_BASE (AHB1PERIPH_BASE + 0x6400)
#define DMA2_Stream0_BASE (DMA2_BASE + 0x010)
#define DMA2_Stream1_BASE (DMA2_BASE + 0x028)
#define DMA2_Stream2_BASE (DMA2_BASE + 0x040)
#define DMA2_Stream3_BASE (DMA2_BASE + 0x058)
#define DMA2_Stream4_BASE (DMA2_BASE + 0x070)
#define DMA2_Stream5_BASE (DMA2_BASE + 0x088)
#define DMA2_Stream6_BASE (DMA2_BASE + 0x0A0)
#define DMA2_Stream7_BASE (DMA2_BASE + 0x0B8)
#define DBGMCU_BASE ((uint32_t)0xE0042000)

#define TIM2 ((TIM_TypeDef *)TIM2_BASE)
#define TIM3 ((TIM_TypeDef *)TIM3_BASE)
#define TIM4 ((TIM_TypeDef *)TIM4_BASE)
#define TIM5 ((TIM_TypeDef *)TIM5_BASE)
#define TIM6 ((TIM_TypeDef *)TIM6_BASE)
#define TIM7 ((TIM_TypeDef *)TIM7_BASE)
#define TIM12 ((TIM_TypeDef *)TIM12_BASE)
#define TIM13 ((TIM_TypeDef *)TIM13_BASE)
#define TIM14 ((TIM_TypeDef *)TIM14_BASE)
#define WWDG ((WWDG_TypeDef *)WWDG_BASE)
#define IWDG ((IWDG_TypeDef *)IWDG_BASE)
#define SPI2 ((SPI_TypeDef *)SPI2_BASE)
#define SPI3 ((SPI_TypeDef *)SPI3_BASE)
#define USART2 ((USART_TypeDef *)USART2_BASE)
#define USART3 ((USART_TypeDef *)USART3_BASE)
#define UART4 ((USART_TypeDef *)UART4_BASE)
#define UART5 ((USART_TypeDef *)UART5_BASE)
#define I2C1 ((I2C_TypeDef *)I2C1_BASE)
#define I2C2 ((I2C_TypeDef *)I2C2_BASE)
#define I2C3 ((I2C_TypeDef *)I2C3_BASE)
#define PWR ((PWR_TypeDef *)PWR_BASE)
#define TIM1 ((TIM_TypeDef *)TIM1_BASE)
#define TIM8 ((TIM_TypeDef *)TIM8_BASE)
#define USART1 ((USART_TypeDef *)USART1_BASE)
#define USART6 ((USART_TypeDef *)USART6_BASE)
#define ADC ((ADC_Common_TypeDef *)ADC_BASE)
#define ADC1 ((ADC_TypeDef *)ADC1_BASE)
#define ADC2 ((ADC_TypeDef *)ADC2_BASE)
#define ADC3 ((ADC_TypeDef *)ADC3_BASE)
#define SPI1 ((SPI_TypeDef *)SPI1_BASE)
#define SYSCFG ((SYSCFG_TypeDef *)SYSCFG_BASE)
#define EXTI ((EXTI_TypeDef *)EXTI_BASE)
#define TIM9 ((TIM_TypeDef *)TIM9_BASE)
#define TIM10 ((TIM_TypeDef *)TIM10_BASE)
#define TIM11 ((TIM_TypeDef *)TIM11_BASE)
#define GPIOA ((GPIO_TypeDef *)GPIOA_BASE)
#define GPIOB ((GPIO_TypeDef *)GPIOB_BASE)
#define GPIOC ((GPIO_TypeDef *)GPIOC_BASE)
#define GPIOD ((GPIO_TypeDef *)GPIOD_BASE)
#define GPIOE ((GPIO_TypeDef *)GPIOE_BASE)
#define GPIOF ((GPIO_TypeDef *)GPIOF_BASE)
#define GPIOG ((GPIO_TypeDef *)GPIOG_BASE)
#define GPIOH ((GPIO_TypeDef *)GPIOH_BASE)
#define GPIOI ((GPIO_TypeDef *)GPIOI_BASE)
#define CRC ((CRC_TypeDef *)CRC_BASE)
#define RCC ((RCC_TypeDef *)RCC_BASE)
#define FLASH ((FLASH_TypeDef *)FLASH_R_BASE)
#define DMA1 ((DMA_TypeDef *)DMA1_BASE)
#define DMA1_Stream0 ((DMA_Stream_TypeDef *)DMA1_Stream0_BASE)
#define DMA1_Stream1 ((DMA_Stream_TypeDef *)DMA1_Stream1_BASE)
#define DMA1_Stream2 ((DMA_Stream_TypeDef *)DMA1_Stream2_BASE)
#define DMA1_Stream3 ((DMA_Stream_TypeDef *)DMA1_Stream3_BASE)
#define DMA1_Stream4 ((DMA_Stream_TypeDef *)DMA1_Stream4_BASE)
#define DMA1_Stream5 ((DMA_Stream_TypeDef *)DMA1_Stream5_BASE)
#define DMA1_Stream6 ((DMA_Stream_TypeDef *)DMA1_Stream6_BASE)
#define DMA1_Stream7 ((DMA_Stream_TypeDef *)DMA1_Stream7_BASE)
#define DMA2 ((DMA_TypeDef *)DMA2_BASE)
#define DMA2_Stream0 ((DMA_Stream_TypeDef *)DMA2_Stream0_BASE)
#define DMA2_Stream1 ((DMA_Stream_TypeDef *)DMA2_Stream1_BASE)
#define DMA2_Stream2 ((DMA_Stream_TypeDef *)DMA2_Stream2_BASE)
#define DMA2_Stream3 ((DMA_Stream_TypeDef *)DMA2_Stream3_BASE)
#define DMA2_Stream4 ((DMA_Stream_TypeDef *)DMA2_Stream4_BASE)
#define DMA2_Stream5 ((DMA_Stream_TypeDef *)DMA2_Stream5_BASE)
#define DMA2_Stream6 ((DMA_Stream_TypeDef *)DMA2_Stream6_BASE)
#define DMA2_Stream7 ((DMA_Stream_TypeDef *)DMA2_Stream7_BASE)
#define DBGMCU ((DBGMCU_TypeDef *)DBGMCU_BASE)

#ifdef USE_STDPERIPH_DRIVER
#include "stm32f4xx_conf.h"
#endif

#endif
