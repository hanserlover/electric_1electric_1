#include "usart.h"

/**********************************************************
***	串口驱动（USART1）
***	PA9  -> USART1_TX  -> 驱动器 R/A/H
***	PA10 -> USART1_RX  <- 驱动器 T/B/L
***	GND  <-> GND（必须共地）
***	115200 8N1，驱动器菜单 P_Serial 需为 UART_FUN
**********************************************************/

__IO bool rxFrameFlag = false;
__IO uint8_t rxCmd[CMD_LEN] = {0};
__IO uint8_t rxCount = 0;

/**
	*	@brief		USART1 初始化（115200 8N1 + DMA接收 + 空闲中断）
	*	@param		无
	*	@retval		无
	*/
void usart1_init(void)
{
	GPIO_InitTypeDef GPIO_InitStructure;
	USART_InitTypeDef USART_InitStructure;
	DMA_InitTypeDef DMA_InitStructure;
	NVIC_InitTypeDef NVIC_InitStructure;

	// 时钟：GPIOA + USART1 挂在 APB2，DMA1 挂在 AHB
	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_USART1, ENABLE);
	RCC_AHBPeriphClockCmd(RCC_AHBPeriph_DMA1, ENABLE);

	// PA9  TX  复用推挽输出
	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_9;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_AF_PP;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	// PA10 RX  浮空输入
	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_10;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_IN_FLOATING;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	// USART1：115200，8位，1停止位，无校验，无流控，收发都开
	USART_InitStructure.USART_BaudRate = 115200;
	USART_InitStructure.USART_WordLength = USART_WordLength_8b;
	USART_InitStructure.USART_StopBits = USART_StopBits_1;
	USART_InitStructure.USART_Parity = USART_Parity_No;
	USART_InitStructure.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
	USART_InitStructure.USART_Mode = USART_Mode_Rx | USART_Mode_Tx;
	USART_Init(USART1, &USART_InitStructure);

	// DMA1_Channel5 = USART1_RX，循环模式，缓冲区 rxCmd
	DMA_DeInit(DMA1_Channel5);
	DMA_InitStructure.DMA_PeripheralBaseAddr = (uint32_t)(&USART1->DR);
	DMA_InitStructure.DMA_MemoryBaseAddr = (uint32_t)rxCmd;
	DMA_InitStructure.DMA_DIR = DMA_DIR_PeripheralSRC;
	DMA_InitStructure.DMA_BufferSize = CMD_LEN;
	DMA_InitStructure.DMA_PeripheralInc = DMA_PeripheralInc_Disable;
	DMA_InitStructure.DMA_MemoryInc = DMA_MemoryInc_Enable;
	DMA_InitStructure.DMA_PeripheralDataSize = DMA_PeripheralDataSize_Byte;
	DMA_InitStructure.DMA_MemoryDataSize = DMA_MemoryDataSize_Byte;
	DMA_InitStructure.DMA_Mode = DMA_Mode_Circular;
	DMA_InitStructure.DMA_Priority = DMA_Priority_High;
	DMA_InitStructure.DMA_M2M = DMA_M2M_Disable;
	DMA_Init(DMA1_Channel5, &DMA_InitStructure);
	DMA_Cmd(DMA1_Channel5, ENABLE);

	// 打开 USART1 的 DMA 接收请求与空闲中断
	USART_DMACmd(USART1, USART_DMAReq_Rx, ENABLE);
	USART_ITConfig(USART1, USART_IT_IDLE, ENABLE);

	NVIC_InitStructure.NVIC_IRQChannel = USART1_IRQn;
	NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1;
	NVIC_InitStructure.NVIC_IRQChannelSubPriority = 1;
	NVIC_InitStructure.NVIC_IRQChannelCmd = ENABLE;
	NVIC_Init(&NVIC_InitStructure);

	USART_Cmd(USART1, ENABLE);
}

/**
	*	@brief		USART1 发送一段数据（阻塞方式）
	*	@param		uint8_t *buf：数据指针；uint16_t len：长度
	*	@retval		无
	*/
void usart1_send(uint8_t *buf, uint16_t len)
{
	uint16_t i;

	for(i = 0; i < len; ++i)
	{
		while(USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET);
		USART_SendData(USART1, buf[i]);
	}

	// 等最后一个字节真正发完
	while(USART_GetFlagStatus(USART1, USART_FLAG_TC) == RESET);
}

/**
	*	@brief		发送字符串（调试用）
	*	@param		char *str：以 0 结尾的字符串
	*	@retval		无
	*/
void usart1_send_str(char *str)
{
	while(*str)
	{
		while(USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET);
		USART_SendData(USART1, (uint8_t)(*str++));
	}
	while(USART_GetFlagStatus(USART1, USART_FLAG_TC) == RESET);
}

/**
	*	@brief		USART1 中断：空闲(IDLE)中断表示一帧接收完毕
	*	@param		无
	*	@retval		无
	*/
void USART1_IRQHandler(void)
{
	if(USART_GetITStatus(USART1, USART_IT_IDLE) != RESET)
	{
		__IO uint16_t tmp;

		tmp = USART1->SR;			// 读 SR
		tmp = USART1->DR;			// 读 DR，清除 IDLE 标志
		(void)tmp;

		// 本帧收到的字节数
		rxCount = (uint8_t)(CMD_LEN - DMA_GetCurrDataCounter(DMA1_Channel5));
		rxFrameFlag = true;
	}
}
