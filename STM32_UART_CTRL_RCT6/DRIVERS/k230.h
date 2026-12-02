#ifndef __K230_H
#define __K230_H

#include "stm32f10x.h"
#include <stdbool.h>

/**********************************************************
***	K230 视觉模块 -> STM32 串口协议接收（USART2）
***
***	接线：
***		K230 排针11脚/GPIO5 (UART2_TXD) -> PA3 (USART2_RX)
***		K230 排针13脚/GPIO6 (UART2_RXD) <- PA2 (USART2_TX) 本协议暂不用
***		GND                     <-> GND（必须共地）
***		115200 8N1
***
***	注意：USART1(PA9/PA10) 已被张大头电机驱动器占用，不要混用
***
***	帧格式（34 字节，小端）：
***		[0] 0xAA  帧头1
***		[1] 0x55  帧头2
***		[2] 25    帧长
***		[3] valid 1=四点有效 0=未识别
***		[4..5]  imgW    图像宽度 uint16
***		[6..7]  imgH    图像高度 uint16
***		[8..23] P1x P1y P2x P2y P3x P3y P4x P4y（各 uint16）
***		[28]    校验 = 前 28 字节之和 & 0xFF
***
***	角点编号（对应题目图2，按 P1->P2->P3->P4 逆时针打靶）：
***		P1 = 左下   P2 = 右下   P3 = 右上   P4 = 左上
***		坐标系：图像坐标，原点左上，x 向右、y 向下，单位像素
**********************************************************/

#define K230_FRAME_LEN      34
#define K230_TIMEOUT_MS     300		// 超过这么久没新帧就认为数据失效

typedef struct
{
	uint8_t  valid;					// 1 = 黑框中点有效
	uint16_t w, h;					// 图像尺寸
	uint16_t cx, cy;				// 黑框中点（绝对坐标）
	uint16_t lx, ly;				// 激光光斑（绝对坐标）
	uint8_t  spot_valid;			// 1 = 检测到光斑
	uint16_t x[4], y[4];			// P1~P4 角点（绝对坐标）
} K230Frame_t;

extern volatile K230Frame_t g_k230;
extern volatile uint8_t     g_k230_new;		// 收到新帧置 1，处理完请清 0
extern volatile uint32_t    g_k230_frames;	// 累计有效帧数（调试用）

void     k230_init(void);			// USART2 + PA2/PA3 + RX 中断
void     k230_poll_ms(void);		// 主循环里每 1ms 调一次，用于超时判断
bool     k230_data_valid(void);		// 带超时判断的可用性
/* 向 K230 发单字节命令
 *   'S'=0x53 开始发送   'P'=0x50 暂停发送   'R'=0x52 软复位(重启 K230)
 */
void     k230_send_cmd(uint8_t cmd);

#define K230_CMD_START   'S'
#define K230_CMD_PAUSE   'P'
#define K230_CMD_REBOOT  'R'

uint16_t k230_norm_cx(void);	/* 黑框中点 X 归一化 0~1000 */
uint16_t k230_norm_cy(void);	/* 黑框中点 Y 归一化 0~1000 */
uint16_t k230_norm_lx(void);	/* 激光光斑 X 归一化 0~1000 */
uint16_t k230_norm_ly(void);	/* 激光光斑 Y 归一化 0~1000 */

#endif
