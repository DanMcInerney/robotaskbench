/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The vector table, in place of startup_stm32f746xx.S's and stm32f7xx_it.c's. The port calls a line's handler from here (rtb_vector), by the chip's names, in the startup file's order
 * (98 lines; 87 is reserved): ROBOTIS's strong definitions (37 in hw/driver/) resolve at link time; every other name
 * is RTB's weak default, which ends the program, as the board would sit in Default_Handler's loop. What
 * stm32f7xx_it.c defined:
 * - SysTick_Handler: HAL_IncTick (osSystickHandler is weak and empty there: the Burger links no RTOS);
 * - the faults (NMI, HardFault, MemManage, BusFault, UsageFault) and SVC, DebugMon, PendSV: nothing raises them in the
 *   PC's program (a fault in the firmware's code is the process's own), so none is in the table;
 * - OTG_FS and OTG_HS: no PCD here (the USB device is port/usb_cdc.c, whose interrupt work runs as its events), so
 *   the weak default. */
#include <stddef.h>

#include "rtb_fatal.h"
#include "rtb_port.h"
#include "stm32f7xx_hal.h"

void rtb_unhandled(void);
void rtb_unhandled(void)
{
    rtb_fatal("an interrupt no handler on the board takes (the startup file's Default_Handler)");
}

void SysTick_Handler(void);
void SysTick_Handler(void) { HAL_IncTick(); }

void WWDG_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void PVD_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TAMP_STAMP_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void RTC_WKUP_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void FLASH_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void RCC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void EXTI0_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void EXTI1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void EXTI2_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void EXTI3_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void EXTI4_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream0_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream2_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream3_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream4_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream5_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream6_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void ADC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN1_TX_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN1_RX0_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN1_RX1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN1_SCE_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void EXTI9_5_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM1_BRK_TIM9_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM1_UP_TIM10_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM1_TRG_COM_TIM11_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM1_CC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM2_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM3_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM4_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C1_EV_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C1_ER_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C2_EV_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C2_ER_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SPI1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SPI2_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void USART1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void USART2_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void USART3_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void EXTI15_10_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void RTC_Alarm_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void OTG_FS_WKUP_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM8_BRK_TIM12_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM8_UP_TIM13_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM8_TRG_COM_TIM14_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM8_CC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA1_Stream7_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void FMC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SDMMC1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM5_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SPI3_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void UART4_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void UART5_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM6_DAC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void TIM7_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream0_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream2_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream3_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream4_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void ETH_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void ETH_WKUP_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN2_TX_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN2_RX0_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN2_RX1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CAN2_SCE_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void OTG_FS_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream5_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream6_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2_Stream7_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void USART6_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C3_EV_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C3_ER_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void OTG_HS_EP1_OUT_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void OTG_HS_EP1_IN_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void OTG_HS_WKUP_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void OTG_HS_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DCMI_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void RNG_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void FPU_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void UART7_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void UART8_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SPI4_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SPI5_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SPI6_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SAI1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void LTDC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void LTDC_ER_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void DMA2D_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SAI2_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void QUADSPI_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void LPTIM1_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void CEC_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C4_EV_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void I2C4_ER_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));
void SPDIF_RX_IRQHandler(void) __attribute__((weak, alias("rtb_unhandled")));

static const rtb_handler table[RTB_IRQ_LINES] = {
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
    FMC_IRQHandler,
    SDMMC1_IRQHandler,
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
    NULL,
    RNG_IRQHandler,
    FPU_IRQHandler,
    UART7_IRQHandler,
    UART8_IRQHandler,
    SPI4_IRQHandler,
    SPI5_IRQHandler,
    SPI6_IRQHandler,
    SAI1_IRQHandler,
    LTDC_IRQHandler,
    LTDC_ER_IRQHandler,
    DMA2D_IRQHandler,
    SAI2_IRQHandler,
    QUADSPI_IRQHandler,
    LPTIM1_IRQHandler,
    CEC_IRQHandler,
    I2C4_EV_IRQHandler,
    I2C4_ER_IRQHandler,
    SPDIF_RX_IRQHandler
};

rtb_handler rtb_vector(int irqn)
{
    if (irqn == RTB_SYSTICK_IRQN)
        return SysTick_Handler;
    if (irqn < 0 || irqn >= RTB_IRQ_LINES || table[irqn] == NULL)
        rtb_fatal("vectors: no vector for line %d", irqn);
    return table[irqn];
}
