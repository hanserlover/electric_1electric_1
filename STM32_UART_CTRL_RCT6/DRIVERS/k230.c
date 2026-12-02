#include "k230.h"

/**********************************************************
***	K230 视觉模块串口接收（USART2，PA2=TX / PA3=RX，115200 8N1）
***	逐字节状态机解析，能自动从错帧/噪声里恢复
**********************************************************/

volatile K230Frame_t g_k230;
volatile uint8_t     g_k230_new = 0;
volatile uint32_t    g_k230_frames = 0;

static uint8_t  s_buf[K230_FRAME_LEN];
static uint8_t  s_idx = 0;
static volatile uint16_t s_age = 0;		// 剩余有效时间（ms）

/**
	*	@brief		USART2 初始化并打开接收中断
	*	@param		无
	*	@retval		无
	*/
void k230_init(void)
{
	GPIO_InitTypeDef	GPIO_InitStructure;
	USART_InitTypeDef	USART_InitStructure;
	NVIC_InitTypeDef	NVIC_InitStructure;

	// GPIOA 挂在 APB2，USART2 挂在 APB1
	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA, ENABLE);
	RCC_APB1PeriphClockCmd(RCC_APB1Periph_USART2, ENABLE);

	// PA2 = USART2_TX 复用推挽
	GPIO_InitStructure.GPIO_Pin		= GPIO_Pin_2;
	GPIO_InitStructure.GPIO_Speed	= GPIO_Speed_50MHz;
	GPIO_InitStructure.GPIO_Mode	= GPIO_Mode_AF_PP;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	// PA3 = USART2_RX 浮空输入
	GPIO_InitStructure.GPIO_Pin		= GPIO_Pin_3;
	GPIO_InitStructure.GPIO_Mode	= GPIO_Mode_IN_FLOATING;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	USART_InitStructure.USART_BaudRate				= 115200;
	USART_InitStructure.USART_WordLength			= USART_WordLength_8b;
	USART_InitStructure.USART_StopBits				= USART_StopBits_1;
	USART_InitStructure.USART_Parity				= USART_Parity_No;
	USART_InitStructure.USART_HardwareFlowControl	= USART_HardwareFlowControl_None;
	USART_InitStructure.USART_Mode					= USART_Mode_Rx | USART_Mode_Tx;
	USART_Init(USART2, &USART_InitStructure);

	// 只开接收非空中断
	USART_ITConfig(USART2, USART_IT_RXNE, ENABLE);

	NVIC_InitStructure.NVIC_IRQChannel						= USART2_IRQn;
	NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority	= 2;
	NVIC_InitStructure.NVIC_IRQChannelSubPriority			= 2;
	NVIC_InitStructure.NVIC_IRQChannelCmd					= ENABLE;
	NVIC_Init(&NVIC_InitStructure);

	USART_Cmd(USART2, ENABLE);

	s_idx			= 0;
	s_age			= 0;
	g_k230.valid	= 0;
	g_k230.w		= 0;
	g_k230.h		= 0;
	g_k230_new		= 0;
}

/**
	*	@brief		喂一个字节进状态机（中断里调用）
	*	@param		b：收到的字节
	*	@retval		无
	*/
static void k230_feed(uint8_t b)
{
	uint8_t i;
	uint8_t sum;

	// 找帧头 0xAA
	if(s_idx == 0)
	{
		if(b == 0xAA) s_buf[s_idx++] = b;
		return;
	}

	// 找帧头 0x55，并处理连续 0xAA 的情况
	if(s_idx == 1)
	{
		if(b == 0x55)
		{
			s_buf[s_idx++] = b;
		}
		else if(b == 0xAA)
		{
			s_buf[0] = 0xAA;		// 保持在帧头1，重新等 0x55
		}
		else
		{
			s_idx = 0;
		}
		return;
	}

	s_buf[s_idx++] = b;
	if(s_idx < K230_FRAME_LEN) return;

	s_idx = 0;
	if(s_buf[2] != K230_FRAME_LEN) return;		// 长度不对，丢弃

	sum = 0;
	for(i = 0; i < K230_FRAME_LEN - 1; i++) sum += s_buf[i];
	if(sum != s_buf[K230_FRAME_LEN - 1]) return;	// 校验失败，丢弃

	// 只在完整通过后才写入，保证主循环看到的永远是完整一帧
	g_k230.valid = s_buf[3];
	g_k230.w = (uint16_t)(s_buf[4] | ((uint16_t)s_buf[5] << 8));
	g_k230.h = (uint16_t)(s_buf[6] | ((uint16_t)s_buf[7] << 8));
	g_k230.cx = (uint16_t)(s_buf[8]  | ((uint16_t)s_buf[9]  << 8));
	g_k230.cy = (uint16_t)(s_buf[10] | ((uint16_t)s_buf[11] << 8));
	g_k230.lx = (uint16_t)(s_buf[12] | ((uint16_t)s_buf[13] << 8));
	g_k230.ly = (uint16_t)(s_buf[14] | ((uint16_t)s_buf[15] << 8));
	g_k230.spot_valid = s_buf[16];

	/* 四个角点，绝对图像坐标 */

	for(i = 0; i < 4; i++)
	{
		g_k230.x[i] = (uint16_t)(s_buf[17 + i * 4] | ((uint16_t)s_buf[18 + i * 4] << 8));
		g_k230.y[i] = (uint16_t)(s_buf[19 + i * 4] | ((uint16_t)s_buf[20 + i * 4] << 8));
	}

	g_k230_frames++;
	g_k230_new = 1;
	s_age = K230_TIMEOUT_MS;
}

/**
	*	@brief		USART2 中断：逐字节喂给状态机
	*/
void USART2_IRQHandler(void)
{
	if(USART_GetITStatus(USART2, USART_IT_RXNE) != RESET)
	{
		uint8_t b = (uint8_t)USART_ReceiveData(USART2);
		k230_feed(b);
	}
}

/**
	*	@brief		向 K230 发单字节命令（USART2_TX -> K230 的 RX）
	*	@param		cmd：K230_CMD_START / K230_CMD_PAUSE / K230_CMD_REBOOT
	*	@retval		无
	*/
void k230_send_cmd(uint8_t cmd)
{
	while(USART_GetFlagStatus(USART2, USART_FLAG_TXE) == RESET)
	{
	}

	USART_SendData(USART2, (uint16_t)cmd);

	while(USART_GetFlagStatus(USART2, USART_FLAG_TC) == RESET)
	{
	}
}


/**
	*	@brief		超时计数（主循环里每 1ms 调一次）
	*	@param		无
	*	@retval		无
	*/
void k230_poll_ms(void)
{
	if(s_age > 0) s_age--;
}

/**
	*	@brief		数据是否可用（valid 且没超时）
	*	@param		无
	*	@retval		true：可以拿来用
	*/
bool k230_data_valid(void)
{
	if(!g_k230.valid)	return false;
	if(s_age == 0)		return false;
	return true;
}

/**
	*	@brief		P1~P4 的 x 归一化到 0~1000
	*	@param		i：0~3 对应 P1~P4
	*	@retval		0~1000
	*/
uint16_t k230_norm_cx(void)
{
	if(g_k230.w == 0) return 500;
	return (uint16_t)((uint32_t)g_k230.cx * 1000 / g_k230.w);
}

/**
	*	@brief		中点 y 归一化 0~1000
	*/
uint16_t k230_norm_cy(void)
{
	if(g_k230.h == 0) return 500;
	return (uint16_t)((uint32_t)g_k230.cy * 1000 / g_k230.h);
}

/**
	*	@brief		激光 x 归一化 0~1000（未检测到光斑时返回 500，即居中）
	*/
uint16_t k230_norm_lx(void)
{
	if(g_k230.spot_valid == 0 || g_k230.w == 0) return 500;
	return (uint16_t)((uint32_t)g_k230.lx * 1000 / g_k230.w);
}

/**
	*	@brief		激光 y 归一化 0~1000
	*/
uint16_t k230_norm_ly(void)
{
	if(g_k230.spot_valid == 0 || g_k230.h == 0) return 500;
	return (uint16_t)((uint32_t)g_k230.ly * 1000 / g_k230.h);
}

