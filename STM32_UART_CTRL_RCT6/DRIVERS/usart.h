#ifndef __USART_H
#define __USART_H

#include "stm32f10x.h"
#include <stdbool.h>

/**********************************************************
***	串口驱动（USART1，PA9=TX，PA10=RX，115200 8N1）
***	工程：STM32_UART_CTRL_RCT6（串口控制 Emm_V5.0 闭环步进）
***	接收：DMA1_Channel5 循环模式 + 空闲(IDLE)中断判定一帧结束
**********************************************************/

#define		CMD_LEN		255

/* 接收缓冲区与帧标志（由 USART1 空闲中断维护） */
extern __IO bool rxFrameFlag;
extern __IO uint8_t rxCmd[CMD_LEN];
extern __IO uint8_t rxCount;

void usart1_init(void);
void usart1_send(uint8_t *buf, uint16_t len);
void usart1_send_str(char *str);

#endif
