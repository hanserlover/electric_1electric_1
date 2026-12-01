#include "board.h"
#include "delay.h"
#include "usart.h"
#include "Emm_V5.h"

/**********************************************************
***	Emm_V5.0步进闭环控制例程（串口通讯控制版）
***	编写作者：ZHANGDATOU（例程原型）
***	本工程：STM32F103RCT6（Makerbase DRG ST-4 V1.0）+ 标准库
***	控制方式：串口 TTL（USART1，115200 8N1，地址1）
***	接线：
***		PA9 (TX)  -> 驱动器 R/A/H
***		PA10(RX)  <- 驱动器 T/B/L
***		GND       <-> GND（必须共地）
***		驱动器菜单 P_Serial 需要是 UART_FUN（默认），波特率 115200
***	现象：
***		上电自检（PC1 亮=收到驱动器应答，通讯正常；PC0 亮=没收到应答）
***		之后电机：正转一圈 -> 停 -> 反转一圈 -> 停 -> 循环
**********************************************************/

#define		MOTOR_ADDR		1		// 电机地址（出厂默认1）
#define		PULSE_PER_REV	3200	// 16细分下，3200个脉冲(0.01°)为一圈

/**
	*	@brief		板载用户 LED 初始化（PC0 黄绿光、PC1 蓝光，低电平点亮）
	*	@param		无
	*	@retval		无
	*/
static void led_init(void)
{
	GPIO_InitTypeDef GPIO_InitStructure;

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC, ENABLE);

	GPIO_InitStructure.GPIO_Pin   = GPIO_Pin_0 | GPIO_Pin_1;
	GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_Out_PP;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOC, &GPIO_InitStructure);

	// 低电平点亮，先输出高电平 = 熄灭
	GPIO_SetBits(GPIOC, GPIO_Pin_0 | GPIO_Pin_1);
}

/**
	*	@brief		两个用户 LED 同时翻转
	*	@param		无
	*	@retval		无
	*/
static void led_toggle(void)
{
	GPIOC->ODR ^= (GPIO_Pin_0 | GPIO_Pin_1);
}

/**
	*	@brief		串口通讯自检：读一次电机实时位置，看是否有应答
	*	@param		无
	*	@retval		true：收到驱动器应答（通讯正常）
	*/
static bool usart_self_test(void)
{
	rxFrameFlag = false;

	// 读取电机实时位置（功能码 0x36），驱动器必定应答
	Emm_V5_Read_Sys_Params(MOTOR_ADDR, S_CPOS);

	// 最多等 200ms
	for(uint16_t i = 0; i < 20; ++i)
	{
		delay_ms(10);
		if(rxFrameFlag)
		{
			rxFrameFlag = false;
			return true;
		}
	}

	rxFrameFlag = false;
	return false;
}

/**
	*	@brief		MAIN函数
	*	@param		无
	*	@retval		无
	*/
int main(void)
{
/**********************************************************
***	初始化板载外设与串口
**********************************************************/
	board_init();
	led_init();
	usart1_init();

/**********************************************************
***	阶段0：串口通讯自检
***		PC1(蓝光) 亮 = 收到了驱动器应答，通讯正常
***		PC0(黄绿) 亮 = 没有应答：查 TX/RX 是否交叉、共地、
***					   驱动器 P_Serial 是否为 UART_FUN、波特率、地址
**********************************************************/
	delay_ms(1000);

	if(usart_self_test())
	{
		GPIO_ResetBits(GPIOC, GPIO_Pin_1);		// PC1 亮：通讯正常
	}
	else
	{
		GPIO_ResetBits(GPIOC, GPIO_Pin_0);		// PC0 亮：没有应答
	}

	delay_ms(1000);

/**********************************************************
***	使能电机（闭环锁轴）
**********************************************************/
	Emm_V5_En_Control(MOTOR_ADDR, true, false);
	delay_ms(500);

/**********************************************************
***	正转一圈 -> 停约2秒 -> 反转一圈 -> 停约2秒 -> 循环
		* 速度 60RPM（一圈约1秒），加速度档位 10
		* 16细分下 3200 个脉冲 = 一圈
		* 每转完一个方向，PC0/PC1 同步翻转一次作为运行指示
**********************************************************/
	while(1)
	{
		// 方向 CW（0），60RPM，加速度10，相对运动 3200 个脉冲
		Emm_V5_Pos_Control(MOTOR_ADDR, 0, 60, 10, PULSE_PER_REV, 0, 0);
		led_toggle();
		delay_ms(3000);

		// 方向 CCW（1），60RPM，加速度10，相对运动 3200 个脉冲
		Emm_V5_Pos_Control(MOTOR_ADDR, 1, 60, 10, PULSE_PER_REV, 0, 0);
		led_toggle();
		delay_ms(3000);
	}
}
