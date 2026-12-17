/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ST's HAL as the Burger's firmware calls it, for the PC: the core's part
 * (init, the tick, delays, the NVIC calls), the clocks (RCC, PWR), the MPU, the flash the EEPROM emulation writes,
 * and the RTC's backup registers. Each function keeps ST HAL 1.2.6's contract (stm32f7xx_hal*.h) for what kept code
 * reaches: the same return values, handle states and callbacks, in the same order. The peripherals with data paths
 * are hal_gpio.c, hal_uart.c and hal_dma.c, hal_spi.c, hal_adc.c and hal_tim.c. */
#include <string.h>

#include "stm32f7xx_hal.h"

#include "rtb_fatal.h"
#include "rtb_port.h"

/* ---- the tick (stm32f7xx_hal.c) */

__IO uint32_t uwTick;
uint32_t uwTickPrio = (1UL << __NVIC_PRIO_BITS); /* invalid until HAL_InitTick */
HAL_TickFreqTypeDef uwTickFreq = HAL_TICK_FREQ_DEFAULT;

static rtb_event systick;

static void systick_fires(void *arg)
{
    (void)arg;
    rtb_event_after(&systick, (rtb_ns)uwTickFreq * RTB_NS_PER_MS, RTB_EVENT_NO_IRQ, systick_fires, NULL);
    rtb_irq_raise(RTB_SYSTICK_IRQN);
}

HAL_StatusTypeDef HAL_Init(void)
{
    rtb_port_io();
    HAL_NVIC_SetPriorityGrouping(NVIC_PRIORITYGROUP_4);
    HAL_InitTick(TICK_INT_PRIORITY);
    HAL_MspInit();
    return HAL_OK;
}

/* SysTick at SystemCoreClock / 1000: its counter restarts, so its first interrupt is a period from now */
HAL_StatusTypeDef HAL_InitTick(uint32_t TickPriority)
{
    rtb_port_io();
    rtb_event_after(&systick, (rtb_ns)uwTickFreq * RTB_NS_PER_MS, RTB_EVENT_NO_IRQ, systick_fires, NULL);
    if (TickPriority >= (1UL << __NVIC_PRIO_BITS))
        return HAL_ERROR;
    HAL_NVIC_SetPriority(SysTick_IRQn, TickPriority, 0U);
    rtb_irq_enable_line(RTB_SYSTICK_IRQN); /* SysTick_Config sets CTRL.TICKINT */
    uwTickPrio = TickPriority;
    return HAL_OK;
}

__weak void HAL_MspInit(void) {}

void HAL_IncTick(void) { uwTick += uwTickFreq; }

uint32_t HAL_GetTick(void)
{
    rtb_port_read_clock();
    return uwTick;
}

/* ST's own loop: the clock moves by the reads and the poll collapse */
void HAL_Delay(uint32_t Delay)
{
    uint32_t tickstart = HAL_GetTick();
    uint32_t wait = Delay;
    if (wait < HAL_MAX_DELAY)
        wait += (uint32_t)uwTickFreq;
    while ((HAL_GetTick() - tickstart) < wait) {
    }
}

/* ---- the NVIC (stm32f7xx_hal_cortex.c) */

void HAL_NVIC_SetPriorityGrouping(uint32_t PriorityGroup)
{
    rtb_port_io();
    rtb_irq_set_grouping(PriorityGroup);
}

void HAL_NVIC_SetPriority(IRQn_Type IRQn, uint32_t PreemptPriority, uint32_t SubPriority)
{
    rtb_port_io();
    rtb_irq_set_priority(IRQn, PreemptPriority, SubPriority);
}

void HAL_NVIC_EnableIRQ(IRQn_Type IRQn)
{
    rtb_port_io();
    rtb_irq_enable_line(IRQn);
}

void HAL_NVIC_DisableIRQ(IRQn_Type IRQn)
{
    rtb_port_io();
    rtb_irq_disable_line(IRQn);
}

/* The MPU's regions change caching and access rights, which the PC's program does not have */
void HAL_MPU_Disable(void) { rtb_port_io(); }
void HAL_MPU_Enable(uint32_t MPU_Control)
{
    (void)MPU_Control;
    rtb_port_io();
}
void HAL_MPU_ConfigRegion(MPU_Region_InitTypeDef *MPU_Init)
{
    (void)MPU_Init;
    rtb_port_io();
}

/* ---- the clocks (stm32f7xx_hal_rcc*.c, stm32f7xx_hal_pwr*.c): the tree as SystemClock_Config sets it */

static struct {
    uint32_t sysclk, ahb_div, apb1_div, apb2_div;
} rcc = {16000000u, 1u, 1u, 1u}; /* the HSI after reset */

void rtb_rcc_set(uint32_t sysclk_hz, uint32_t ahb_div, uint32_t apb1_div, uint32_t apb2_div)
{
    rcc.sysclk = sysclk_hz;
    rcc.ahb_div = ahb_div;
    rcc.apb1_div = apb1_div;
    rcc.apb2_div = apb2_div;
    SystemCoreClock = sysclk_hz / ahb_div;
}
uint32_t rtb_rcc_pclk1(void) { return rcc.sysclk / rcc.ahb_div / rcc.apb1_div; }
uint32_t rtb_rcc_pclk2(void) { return rcc.sysclk / rcc.ahb_div / rcc.apb2_div; }

/* The oscillators kept code turns on (the LSE for the RTC): they start, as on a board with its crystal fitted */
HAL_StatusTypeDef HAL_RCC_OscConfig(RCC_OscInitTypeDef *RCC_OscInitStruct)
{
    (void)RCC_OscInitStruct;
    rtb_port_io();
    return HAL_OK;
}

/* The UARTs' and the RTC's kernel clocks: what the models time by is the bus clock, so the choice is recorded
 * nowhere */
HAL_StatusTypeDef HAL_RCCEx_PeriphCLKConfig(RCC_PeriphCLKInitTypeDef *PeriphClkInit)
{
    (void)PeriphClkInit;
    rtb_port_io();
    return HAL_OK;
}

void HAL_PWR_EnableBkUpAccess(void) { rtb_port_io(); }
void HAL_PWR_DisableBkUpAccess(void) { rtb_port_io(); }

/* ---- the flash (stm32f7xx_hal_flash*.c): drv_eeprom.c's emulation in sectors 2 and 3 */

/* The STM32F746's sectors: four of 32 KB, one of 128 KB, three of 256 KB (RM0385 §3.3.2) */
static const uint32_t sector_base[FLASH_SECTOR_TOTAL + 1] = {
    0x08000000u, 0x08008000u, 0x08010000u, 0x08018000u, 0x08020000u, 0x08040000u, 0x08080000u, 0x080C0000u,
    0x08100000u};
/* Erase and program times, the datasheet's typicals at x32 parallelism, which VOLTAGE_RANGE_3 (2.7-3.6 V) selects for
 * drv_eeprom.c's erases (DocID027590 Rev 4, Table 48): a 32 KB sector 200 ms, 128 KB 500 ms,
 * 256 KB 1 s; one program 16 us at any size (its half-words are x16, the same row). The CPU stalls on the busy flash it
 * runs from, so nothing runs meanwhile: interrupts that fall due are taken once it ends, each line once. */
#define PROGRAM_NS (16ull * RTB_NS_PER_US)

static rtb_ns erase_ns(uint32_t size)
{
    switch (size) {
    case 0x8000u:
        return 200ull * RTB_NS_PER_MS;
    case 0x20000u:
        return 500ull * RTB_NS_PER_MS;
    default: /* 0x40000 */
        return 1000ull * RTB_NS_PER_MS;
    }
}

static int unlocked;

static void stall(rtb_ns ns)
{
    uint32_t mask = __get_PRIMASK();
    __disable_irq();
    rtb_port_advance(rtb_now() + ns);
    __set_PRIMASK(mask);
}

HAL_StatusTypeDef HAL_FLASH_Unlock(void)
{
    rtb_port_io();
    unlocked = 1;
    return HAL_OK;
}

HAL_StatusTypeDef HAL_FLASHEx_Erase(FLASH_EraseInitTypeDef *pEraseInit, uint32_t *SectorError)
{
    rtb_port_io();
    if (!unlocked)
        return HAL_ERROR;
    if (pEraseInit->TypeErase != FLASH_TYPEERASE_SECTORS)
        rtb_fatal("flash: a mass erase; kept code erases sectors");
    *SectorError = 0xFFFFFFFFu;
    for (uint32_t s = pEraseInit->Sector; s < pEraseInit->Sector + pEraseInit->NbSectors; s++) {
        if (s >= FLASH_SECTOR_TOTAL)
            rtb_fatal("flash: no sector %u", (unsigned)s);
        uint32_t size = sector_base[s + 1] - sector_base[s];
        memset((void *)(uintptr_t)sector_base[s], 0xFF, size);
        stall(erase_ns(size));
    }
    return HAL_OK;
}

/* Programming clears bits: what is written lands ANDed onto what is there */
HAL_StatusTypeDef HAL_FLASH_Program(uint32_t TypeProgram, uint32_t Address, uint64_t Data)
{
    rtb_port_io();
    if (!unlocked)
        return HAL_ERROR;
    if (Address < RTB_FLASH_BASE || Address >= RTB_FLASH_BASE + RTB_FLASH_SIZE)
        rtb_fatal("flash: programming 0x%08X, outside the flash", (unsigned)Address);
    switch (TypeProgram) {
    case FLASH_TYPEPROGRAM_BYTE:
        *(volatile uint8_t *)(uintptr_t)Address &= (uint8_t)Data;
        break;
    case FLASH_TYPEPROGRAM_HALFWORD:
        *(volatile uint16_t *)(uintptr_t)Address &= (uint16_t)Data;
        break;
    case FLASH_TYPEPROGRAM_WORD:
        *(volatile uint32_t *)(uintptr_t)Address &= (uint32_t)Data;
        break;
    default:
        *(volatile uint64_t *)(uintptr_t)Address &= Data;
        break;
    }
    stall(PROGRAM_NS);
    return HAL_OK;
}

/* ---- the RTC (stm32f7xx_hal_rtc*.c): drv_rtc.c's boot setup and its backup registers */

HAL_StatusTypeDef HAL_RTC_Init(RTC_HandleTypeDef *hrtc)
{
    rtb_port_io();
    if (hrtc == NULL)
        return HAL_ERROR;
    if (hrtc->State == HAL_RTC_STATE_RESET) {
        hrtc->Lock = HAL_UNLOCKED;
        HAL_RTC_MspInit(hrtc);
    }
    hrtc->State = HAL_RTC_STATE_READY;
    return HAL_OK;
}

__weak void HAL_RTC_MspInit(RTC_HandleTypeDef *hrtc) { (void)hrtc; }

/* The calendar is set at boot and read nowhere in kept code */
HAL_StatusTypeDef HAL_RTC_SetTime(RTC_HandleTypeDef *hrtc, RTC_TimeTypeDef *sTime, uint32_t Format)
{
    (void)hrtc;
    (void)sTime;
    (void)Format;
    rtb_port_io();
    return HAL_OK;
}

HAL_StatusTypeDef HAL_RTC_SetDate(RTC_HandleTypeDef *hrtc, RTC_DateTypeDef *sDate, uint32_t Format)
{
    (void)hrtc;
    (void)sDate;
    (void)Format;
    rtb_port_io();
    return HAL_OK;
}

/* The backup registers are the RTC's own, BKP0R onwards, in the mapped peripheral memory */
uint32_t HAL_RTCEx_BKUPRead(RTC_HandleTypeDef *hrtc, uint32_t BackupRegister)
{
    /* a read: not I/O (rtb_port.h) */
    return (&hrtc->Instance->BKP0R)[BackupRegister];
}

void HAL_RTCEx_BKUPWrite(RTC_HandleTypeDef *hrtc, uint32_t BackupRegister, uint32_t Data)
{
    rtb_port_io();
    (&hrtc->Instance->BKP0R)[BackupRegister] = Data;
}

/* ---- what kept code links but the Burger never starts: no I2C or CAN peripheral is initialised (HAL_I2C_Init and
 * HAL_CAN_Init are in no reached path), so their lines are never enabled and these never run */

void HAL_I2C_EV_IRQHandler(I2C_HandleTypeDef *hi2c)
{
    (void)hi2c;
    rtb_fatal("an I2C event interrupt: the Burger initialises no I2C");
}

void HAL_I2C_ER_IRQHandler(I2C_HandleTypeDef *hi2c)
{
    (void)hi2c;
    rtb_fatal("an I2C error interrupt: the Burger initialises no I2C");
}

void HAL_CAN_IRQHandler(CAN_HandleTypeDef *hcan)
{
    (void)hcan;
    rtb_fatal("a CAN interrupt: the Burger initialises no CAN");
}

HAL_StatusTypeDef HAL_CAN_GetRxMessage(CAN_HandleTypeDef *hcan, uint32_t RxFifo, CAN_RxHeaderTypeDef *pHeader,
                                       uint8_t aData[])
{
    (void)hcan;
    (void)RxFifo;
    (void)pHeader;
    (void)aData;
    rtb_fatal("a CAN receive: the Burger initialises no CAN");
}
