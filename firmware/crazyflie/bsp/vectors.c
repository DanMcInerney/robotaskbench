/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The vector table, in place of startup_stm32f40xx.S's g_pfnVectors.
 *
 *
 * Every handler name the STM32F405's table has, in its order (exception numbers 0-97: 16 core exceptions, then the
 * 82 interrupt lines of stm32f4xx.h's IRQn_Type), is a weak alias of rtb_unexpected_handler here. A strong definition
 * anywhere in the program wins, as with the startup file's .weak/.thumb_set pairs: Bitcraze's kept drivers (exti.c's
 * EXTIx_IRQHandler, motors.c's TIM2_IRQHandler, uart1.c's USART3_IRQHandler, ...) and RTB's replaced nvic.c's core
 * exception handlers (SysTick_Handler, HardFault_Handler, ...); RTB's other replaced drivers deliver their completions
 * as clock events named after the line instead (firmware/common/rtb_clock.h). The table also keeps those strong
 * handlers in a --gc-sections link, as the startup file's reference does on the ARM.
 *
 * The port delivers exception n by calling rtb_vector(n) between rtb_isr_enter(n) and rtb_isr_leave()
 * (port/rtb_port.h). An interrupt nobody handles ends the process as an RTB fault: on the drone it would spin in
 * Default_Handler's infinite loop until the watchdog bit. */
#include <stddef.h>

#include "rtb.h"
#include "rtb_port.h"

void rtb_unexpected_handler(void);

#define RTB_VECTOR_NAMES(X)                                                                                           \
    X(Reset_Handler) X(NMI_Handler) X(HardFault_Handler) X(MemManage_Handler) X(BusFault_Handler)                     \
    X(UsageFault_Handler) X(SVC_Handler) X(DebugMon_Handler) X(PendSV_Handler) X(SysTick_Handler)                     \
    X(WWDG_IRQHandler) X(PVD_IRQHandler) X(TAMP_STAMP_IRQHandler) X(RTC_WKUP_IRQHandler) X(FLASH_IRQHandler)          \
    X(RCC_IRQHandler) X(EXTI0_IRQHandler) X(EXTI1_IRQHandler) X(EXTI2_IRQHandler) X(EXTI3_IRQHandler)                 \
    X(EXTI4_IRQHandler) X(DMA1_Stream0_IRQHandler) X(DMA1_Stream1_IRQHandler) X(DMA1_Stream2_IRQHandler)              \
    X(DMA1_Stream3_IRQHandler) X(DMA1_Stream4_IRQHandler) X(DMA1_Stream5_IRQHandler) X(DMA1_Stream6_IRQHandler)       \
    X(ADC_IRQHandler) X(CAN1_TX_IRQHandler) X(CAN1_RX0_IRQHandler) X(CAN1_RX1_IRQHandler) X(CAN1_SCE_IRQHandler)      \
    X(EXTI9_5_IRQHandler) X(TIM1_BRK_TIM9_IRQHandler) X(TIM1_UP_TIM10_IRQHandler) X(TIM1_TRG_COM_TIM11_IRQHandler)    \
    X(TIM1_CC_IRQHandler) X(TIM2_IRQHandler) X(TIM3_IRQHandler) X(TIM4_IRQHandler) X(I2C1_EV_IRQHandler)              \
    X(I2C1_ER_IRQHandler) X(I2C2_EV_IRQHandler) X(I2C2_ER_IRQHandler) X(SPI1_IRQHandler) X(SPI2_IRQHandler)           \
    X(USART1_IRQHandler) X(USART2_IRQHandler) X(USART3_IRQHandler) X(EXTI15_10_IRQHandler) X(RTC_Alarm_IRQHandler)    \
    X(OTG_FS_WKUP_IRQHandler) X(TIM8_BRK_TIM12_IRQHandler) X(TIM8_UP_TIM13_IRQHandler)                               \
    X(TIM8_TRG_COM_TIM14_IRQHandler) X(TIM8_CC_IRQHandler) X(DMA1_Stream7_IRQHandler) X(FSMC_IRQHandler)              \
    X(SDIO_IRQHandler) X(TIM5_IRQHandler) X(SPI3_IRQHandler) X(UART4_IRQHandler) X(UART5_IRQHandler)                  \
    X(TIM6_DAC_IRQHandler) X(TIM7_IRQHandler) X(DMA2_Stream0_IRQHandler) X(DMA2_Stream1_IRQHandler)                   \
    X(DMA2_Stream2_IRQHandler) X(DMA2_Stream3_IRQHandler) X(DMA2_Stream4_IRQHandler) X(ETH_IRQHandler)                \
    X(ETH_WKUP_IRQHandler) X(CAN2_TX_IRQHandler) X(CAN2_RX0_IRQHandler) X(CAN2_RX1_IRQHandler)                       \
    X(CAN2_SCE_IRQHandler) X(OTG_FS_IRQHandler) X(DMA2_Stream5_IRQHandler) X(DMA2_Stream6_IRQHandler)                 \
    X(DMA2_Stream7_IRQHandler) X(USART6_IRQHandler) X(I2C3_EV_IRQHandler) X(I2C3_ER_IRQHandler)                       \
    X(OTG_HS_EP1_OUT_IRQHandler) X(OTG_HS_EP1_IN_IRQHandler) X(OTG_HS_WKUP_IRQHandler) X(OTG_HS_IRQHandler)          \
    X(DCMI_IRQHandler) X(CRYP_IRQHandler) X(HASH_RNG_IRQHandler) X(FPU_IRQHandler)

#define RTB_WEAK_HANDLER(name) void name(void) __attribute__((weak, alias("rtb_unexpected_handler")));
RTB_VECTOR_NAMES(RTB_WEAK_HANDLER)

/* Exception numbers, as the ARM table lays them out (0 is the initial stack pointer; 7-10 and 13 are reserved) */
static const rtb_handler vectors[16 + RTB_IRQ_LINES] = {
    NULL,
    Reset_Handler,
    NMI_Handler,
    HardFault_Handler,
    MemManage_Handler,
    BusFault_Handler,
    UsageFault_Handler,
    NULL,
    NULL,
    NULL,
    NULL,
    SVC_Handler,
    DebugMon_Handler,
    NULL,
    PendSV_Handler,
    SysTick_Handler,
    WWDG_IRQHandler,
    PVD_IRQHandler,
    TAMP_STAMP_IRQHandler,
    RTC_WKUP_IRQHandler,
    FLASH_IRQHandler,
    RCC_IRQHandler,
    EXTI0_IRQHandler,
    EXTI1_IRQHandler,
    EXTI2_IRQHandler,
    EXTI3_IRQHandler,
    EXTI4_IRQHandler,
    DMA1_Stream0_IRQHandler,
    DMA1_Stream1_IRQHandler,
    DMA1_Stream2_IRQHandler,
    DMA1_Stream3_IRQHandler,
    DMA1_Stream4_IRQHandler,
    DMA1_Stream5_IRQHandler,
    DMA1_Stream6_IRQHandler,
    ADC_IRQHandler,
    CAN1_TX_IRQHandler,
    CAN1_RX0_IRQHandler,
    CAN1_RX1_IRQHandler,
    CAN1_SCE_IRQHandler,
    EXTI9_5_IRQHandler,
    TIM1_BRK_TIM9_IRQHandler,
    TIM1_UP_TIM10_IRQHandler,
    TIM1_TRG_COM_TIM11_IRQHandler,
    TIM1_CC_IRQHandler,
    TIM2_IRQHandler,
    TIM3_IRQHandler,
    TIM4_IRQHandler,
    I2C1_EV_IRQHandler,
    I2C1_ER_IRQHandler,
    I2C2_EV_IRQHandler,
    I2C2_ER_IRQHandler,
    SPI1_IRQHandler,
    SPI2_IRQHandler,
    USART1_IRQHandler,
    USART2_IRQHandler,
    USART3_IRQHandler,
    EXTI15_10_IRQHandler,
    RTC_Alarm_IRQHandler,
    OTG_FS_WKUP_IRQHandler,
    TIM8_BRK_TIM12_IRQHandler,
    TIM8_UP_TIM13_IRQHandler,
    TIM8_TRG_COM_TIM14_IRQHandler,
    TIM8_CC_IRQHandler,
    DMA1_Stream7_IRQHandler,
    FSMC_IRQHandler,
    SDIO_IRQHandler,
    TIM5_IRQHandler,
    SPI3_IRQHandler,
    UART4_IRQHandler,
    UART5_IRQHandler,
    TIM6_DAC_IRQHandler,
    TIM7_IRQHandler,
    DMA2_Stream0_IRQHandler,
    DMA2_Stream1_IRQHandler,
    DMA2_Stream2_IRQHandler,
    DMA2_Stream3_IRQHandler,
    DMA2_Stream4_IRQHandler,
    ETH_IRQHandler,
    ETH_WKUP_IRQHandler,
    CAN2_TX_IRQHandler,
    CAN2_RX0_IRQHandler,
    CAN2_RX1_IRQHandler,
    CAN2_SCE_IRQHandler,
    OTG_FS_IRQHandler,
    DMA2_Stream5_IRQHandler,
    DMA2_Stream6_IRQHandler,
    DMA2_Stream7_IRQHandler,
    USART6_IRQHandler,
    I2C3_EV_IRQHandler,
    I2C3_ER_IRQHandler,
    OTG_HS_EP1_OUT_IRQHandler,
    OTG_HS_EP1_IN_IRQHandler,
    OTG_HS_WKUP_IRQHandler,
    OTG_HS_IRQHandler,
    DCMI_IRQHandler,
    CRYP_IRQHandler,
    HASH_RNG_IRQHandler,
    FPU_IRQHandler,
};
_Static_assert(sizeof(vectors) / sizeof(vectors[0]) == 98, "the STM32F405 vector table has 98 entries");

void rtb_unexpected_handler(void)
{
    rtb_fatal("exception %d has no handler (the drone would spin in Default_Handler)", rtb_isr_active());
}

rtb_handler rtb_vector(int exception_number)
{
    if (exception_number <= 0 || exception_number >= (int)(sizeof(vectors) / sizeof(vectors[0])) ||
        vectors[exception_number] == NULL)
        rtb_fatal("exception %d is not in the vector table", exception_number);
    return vectors[exception_number];
}

/* For the B0 probe and the boot test: 1 if the handler for exception n is a strong definition (not the default). */
int rtb_vector_is_handled(int exception_number)
{
    return exception_number > 0 && exception_number < (int)(sizeof(vectors) / sizeof(vectors[0])) &&
           vectors[exception_number] != NULL && vectors[exception_number] != rtb_unexpected_handler;
}
