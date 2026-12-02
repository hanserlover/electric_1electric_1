#include "board.h"
#include "delay.h"
#include "usart.h"
#include "k230.h"

/**********************************************************
***	K230 视觉链路验证程序（第（2）项 静态靶面四点打靶）
***
***	本程序只做一件事：把 K230 发来的 P1~P4 收下来并打出来
***		确认链路通了，再换回带电机的正式程序
***
***	接线（验证阶段）：
***		K230 GPIO11(TX) -> PA3 (USART2_RX)
***		K230 GPIO12(RX) -> 不用
***		K230 GND        -> GND（必须共地）
***
***		电脑 USB-TTL    -> PA9 (USART1_TX)
***		电脑 USB-TTL RX -> PA10(USART1_RX)  本程序只用 TX
***		USB-TTL GND     -> GND
***		串口助手 115200 8N1
***
***	注意：验证阶段 USART1 接的是电脑，不是电机驱动器。
***		  张大头驱动器要先拔下来，否则它也会收到这些调试文本。
***
***	现象：
***		PC1(蓝) 亮 = 收到有效四点（valid=1）
***		PC0(黄绿) 亮 = 收到帧但 valid=0（K230 还没锁定）
***		串口助手每 10 帧打印一行四点坐标
**********************************************************/

/**
	*	@brief		板载用户 LED 初始化（PC0 黄绿光、PC1 蓝光，低电平点亮）
	*/
static void led_init(void)
{
	GPIO_InitTypeDef GPIO_InitStructure;

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC, ENABLE);

	GPIO_InitStructure.GPIO_Pin   = GPIO_Pin_0 | GPIO_Pin_1;
	GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_Out_PP;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOC, &GPIO_InitStructure);

	GPIO_SetBits(GPIOC, GPIO_Pin_0 | GPIO_Pin_1);	// 低电平点亮，先熄灭
}

/**
	*	@brief		发一个无符号整数（避免依赖 printf/MicroLIB）
	*/
static void send_u16(uint16_t v)
{
	char	t[6];
	uint8_t	n = 0;
	char	c;

	if(v == 0)
	{
		c = '0';
		usart1_send((uint8_t *)&c, 1);
		return;
	}

	while(v > 0 && n < 6)
	{
		t[n++] = (char)('0' + (v % 10));
		v /= 10;
	}
	while(n > 0)
	{
		c = t[--n];
		usart1_send((uint8_t *)&c, 1);
	}
}

/**
	*	@brief		MAIN
	*/
int main(void)
{
	uint8_t	 i;
	uint8_t	 lock_shown = 0;

	board_init();
	led_init();
	usart1_init();			// 验证阶段：接电脑看输出
	k230_init();			// USART2：接 K230

	usart1_send_str("\r\n=== K230 link test ===\r\n");
	usart1_send_str("waiting for frames...\r\n");

	while(1)
	{
		if(g_k230_new)
		{
			g_k230_new = 0;

			if(k230_data_valid())
			{
				// 有效：蓝灯亮
				if(!lock_shown)
				{
					lock_shown = 1;
					GPIO_ResetBits(GPIOC, GPIO_Pin_1);
					GPIO_SetBits(GPIOC, GPIO_Pin_0);
					usart1_send_str("-> valid=1, target locked\r\n");
				}

				// 每 10 帧打印一次：黑框中点 + 激光光斑
				if((g_k230_frames % 10) == 0)
				{
					usart1_send_str("mid(");
					send_u16(g_k230.cx);
					usart1_send_str(",");
					send_u16(g_k230.cy);
					usart1_send_str(") laser(");
					if(g_k230.spot_valid)
					{
						send_u16(g_k230.lx);
						usart1_send_str(",");
						send_u16(g_k230.ly);
					}
					else
					{
						usart1_send_str("-,-");
					}
					usart1_send_str(") img ");
					send_u16(g_k230.w);
					usart1_send_str("x");
					send_u16(g_k230.h);
					usart1_send_str(" frames=");
					send_u16((uint16_t)(g_k230_frames & 0xFFFF));
					usart1_send_str("\r\n");
				}
			}
			else
			{
				// 收到帧但无效：黄绿灯亮
				if(lock_shown)
				{
					lock_shown = 0;
					GPIO_ResetBits(GPIOC, GPIO_Pin_0);
					GPIO_SetBits(GPIOC, GPIO_Pin_1);
					usart1_send_str("-> valid=0, lost\r\n");
				}
			}
		}

		delay_ms(1);
		k230_poll_ms();		// 超时计数，必须每 1ms 调一次
	}
}
