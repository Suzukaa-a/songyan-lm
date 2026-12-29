#!/usr/bin/env python3
"""Make code-switch prompts from approved training transcripts, keeping the source of each sentence.

Usage: PYTHONPATH=src python scripts/prepare_bilingual_speech.py --speech corpus_plus_fixed \
  --golden ../golden_eval_v10 --ime eval --panel switch_panel --out prompts.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

from prepare_unified_speech import APPROVED, isolate
from songyan_omni.data_utils import to_simplified
from songyan_omni.eval_isolator import normalize_for_isolation, uses_qwen_asr_transcript

# Substitute whole segmented words only. Avoid personal names, acronyms, numbers and
# prompts whose pronunciation would depend on guessing an expansion.
WORDS = """
会议 meeting 讨论 discussion 日程 schedule 日历 calendar 工作日 weekday
出差 business_trip 客户 client 经理 manager 同事 colleague 老板 boss
项目 project 团队 team 组长 team_leader 面试 interview 岗位 position
简历 resume 实习 internship 实习生 intern 职业 career 合同 contract
协议 agreement 任务 task 反馈 feedback 报告 report 数据 data
表格 spreadsheet 附件 attachment 邮件 email 信箱 inbox 文档 document
草稿 draft 演示 demo 材料 material 地址 address 地址簿 contacts
时间表 timetable 进度 progress 计划 plan 方案 proposal 活动 event
流程 process 标准 standard 要求 requirement 结果 result 目标 goal
想法 idea 重点 focus 优先级 priority 细节 detail 原因 reason
问题 problem 经验 experience 例子 example 案例 case 方向 direction
方法 method 效率 efficiency 影响 impact 决定 decision 风险 risk
战略 strategy 策略 strategy 机会 opportunity 挑战 challenge 变化 change
压力 pressure 困难 difficulty 冲突 conflict 培训 training
资源 resource 预算 budget 费用 fee 收入 income 工资 salary
奖金 bonus 利润 profit 现金 cash 投资 investment 市场 market
营销 marketing 广告 advertising 品牌 brand 公司 company 公司总部 headquarters
企业 business 生意 business 产品 product 功能 feature 质量 quality
设计 design 服务 service 价格 price 需求 demand 用户 user
顾客 customer 经销商 dealer 供应商 supplier 工厂 factory 仓库 warehouse
订单 order 发票 invoice 付款 payment 退款 refund 余额 balance
银行 bank 信用卡 credit_card 折扣 discount 优惠券 coupon 礼物 gift
包装 package 购物车 shopping_cart 商店 store 商场 mall 超市 supermarket
办公室 office 会议室 meeting_room 电梯 elevator 前台 front_desk
大厅 lobby 楼层 floor 大楼 building 公寓 apartment 房间 room
卧室 bedroom 客厅 living_room 浴室 bathroom 厨房 kitchen 阳台 balcony
花园 garden 车库 garage 地板 floor 门口 entrance 窗户 window
桌子 table 椅子 chair 沙发 sofa 书架 bookshelf 冰箱 fridge
空调 air_conditioner 电视 television 屏幕 screen 相机 camera 镜头 lens
手机 phone 电脑 computer 计算机 computer 笔记本电脑 laptop 平板电脑 tablet
键盘 keyboard 鼠标 mouse 显示器 monitor 打印机 printer 充电器 charger
耳机 headphones 电池 battery 无线网络 WiFi 网络 network 信号 signal
密码 password 安全 security 隐私 privacy 账号 account 账户 account
系统 system 软件 software 硬件 hardware 网站 website 网页 web_page
页面 page 链接 link 界面 interface 窗口 window 浏览器 browser
文件 file 文件夹 folder 照片 photo 图片 image 视频 video
音频 audio 音乐 music 声音 sound 消息 message 信息 information
通知 notification 设置 settings 按钮 button 屏保 screen_saver 标签 tag
菜单 menu 图标 icon 选项 option 工具 tool 程序 program
平台 platform 应用 app 版本 version 模式 mode 模型 model
技术 technology 科技 technology 代码 code 服务器 server 快捷键 shortcut
数据库 database 语言 language 结构 structure 算法 algorithm 格式 format
程序员 programmer 工程师 engineer 开发者 developer 开发人员 developer 设计师 designer
性能 performance 内存 memory 速度 speed 容量 capacity 设备 device
芯片 chip 指令 instruction 数值 value 字母 letter 字体 font
标题 title 文章 article 作者 author 读者 reader 文字 text
内容 content 主题 topic 话题 topic 故事 story
场景 scene 背景 background 风格 style 趋势 trend 新闻 news
节目 show 频道 channel 电影 movie 角色 character 明星 star
演员 actor 导演 director 编剧 writer 舞台 stage 表演 performance
观众 audience 歌手 singer 歌曲 song 乐队 band 专辑 album
吉他 guitar 钢琴 piano 剧院 theater 艺术 art 艺术家 artist
博物馆 museum 文化 culture 历史 history 城市 city 国家 country
地区 region 地方 place 位置 location 路线 route 地图 map
旅行 trip 旅游团 tour_group 假期 vacation 周末 weekend 假日 holiday
景点 attraction 游客 visitor 旅客 passenger 航班 flight 机场 airport
飞机 plane 机票 ticket 护照 passport 签证 visa 行李 luggage
酒店 hotel 旅馆 hotel 餐厅 restaurant 咖啡馆 cafe 咖啡店 coffee_shop
早餐 breakfast 午餐 lunch 晚餐 dinner 午饭 lunch 晚饭 dinner
咖啡 coffee 奶茶 milk_tea 牛奶 milk 饮料 drink 啤酒 beer
红酒 red_wine 果汁 juice 甜点 dessert 冰淇淋 ice_cream 蛋糕 cake
巧克力 chocolate 水果 fruit 苹果 apple 香蕉 banana 蔬菜 vegetables
面包 bread 披萨 pizza 汉堡 burger 沙拉 salad 三明治 sandwich
牛排 steak 鸡肉 chicken 牛肉 beef 鸡蛋 egg 海鲜 seafood
食物 food 味道 taste 配料 ingredients 食谱 recipe 汤匙 spoon
冰块 ice 瓶子 bottle 玻璃杯 glass 杯子 cup 盘子 plate
停车场 parking_lot 交通 traffic 汽车 car 出租车 taxi 地铁 subway
车站 station 公交车 bus 自行车 bike 高铁 high_speed_rail 司机 driver
自行车道 bike_lane 高速公路 highway 公园 park 街道 street 邻居 neighbor
大学 university 学院 college 学校 school 高中 high_school 小学 primary_school
校长 principal 老师 teacher 教授 professor 学生 student 同学 classmate
课程 course 教室 classroom 校园 campus 宿舍 dorm 图书馆 library
礼堂 auditorium 实验室 lab 作业 homework 考试 exam 期末考试 final_exam
成绩 grade 分数 score 专业 major 学费 tuition 奖学金 scholarship
学期 semester 论文 paper 毕业生 graduate 课题 topic 实验 experiment
研究 research 调查 survey 资料 material 数据分析 data_analysis 科学 science
数学 math 英语 English 英文 English 中文 Chinese 单词 word
词汇 vocabulary 语法 grammar 发音 pronunciation 口音 accent 句子 sentence
字典 dictionary 练习 exercise 教材 textbook 书店 bookstore 书包 backpack
游戏 game 玩家 player 比赛 match 球队 team 教练 coach
冠军 champion 球员 player 运动员 athlete 运动 sports 篮球 basketball
足球 football 网球 tennis 健身房 gym 训练 training 跑步机 treadmill
舞蹈 dance 爱好 hobby 朋友 friend 家庭 family 家人 family
父母 parents 爸爸 dad 妈妈 mom 孩子 kids 宝宝 baby
婚礼 wedding 生日 birthday 聚会 party 派对 party 约会 date
关系 relationship 沟通 communication 对话 conversation 交流 communication 文化差异 cultural_difference
感觉 feeling 情绪 emotion 心情 mood 原则 principle 态度 attitude
价值 value 性格 personality 习惯 habit 能力 ability 特色 feature
印象 impression 记忆 memory 梦想 dream 信心 confidence 自信 confidence
条件 condition 情况 situation 环境 environment 空间 space 距离 distance
空闲时间 free_time 生活方式 lifestyle 社会 society 人口 population 年龄 age
健康 health 身体 body 医院 hospital 医生 doctor 护士 nurse
药物 medicine 疫苗 vaccine 症状 symptoms 病人 patient 病毒 virus
手术 surgery 保险 insurance 睡眠 sleep 饮食 diet 体重 weight
能量 energy 温度 temperature 天气 weather 气候 climate 空气 air
海滩 beach 海边 seaside 海洋 ocean 森林 forest 山谷 valley
海岛 island 动物 animal 宠物 pet 衣服 clothes 鞋子 shoes
外套 jacket 裙子 dress 帽子 hat 颜色 color 尺寸 size
颜色搭配 color_scheme 时尚 fashion 流行音乐 pop_music 运动鞋 sneakers
更新 update 确认 confirm 检查 check 分享 share 取消 cancel
预订 book 预约 book 剪辑 edit 拍照 take_photos 下载 download
上传 upload 删除 delete 复制 copy 粘贴 paste 保存 save
重启 restart 安装 install 登录 log_in 注册 sign_up 搜索 search
发送 send 回复 reply 转发 forward 联系 contact 帮助 help
支持 support 选择 choose 比较 compare 尝试 try 使用 use
理解 understand 解释 explain 描述 describe 表达 express 解决 solve
推荐 recommend 申请 apply 参加 join 保护 protect 考虑 consider
接受 accept 拒绝 reject 放弃 give_up 坚持 keep_going 继续 continue
完成 finish 开始 start 停止 stop 等待 wait 准备 prepare
合作 work_together 总结 summarize 调整 adjust 修改 edit 提醒 remind
放松 relax 休息 take_a_break 迟到 late 忙碌 busy 紧张 nervous
开心 happy 兴奋 excited 害怕 scared 担心 worried 无聊 bored
尴尬 awkward 失望 disappointed 满意 satisfied 舒服 comfortable 方便 convenient
有趣 interesting 重要 important 特殊 special 自然 natural 正常 normal
独立 independent 直接 direct 具体 specific 清楚 clear
明显 obvious 安静 quiet 轻松 easy 简单 simple 复杂 complicated
完美 perfect 特别 special 基础 basic 便宜 cheap 昂贵 expensive
流行 popular 提前 in_advance 至少 at_least 毫无疑问 without_a_doubt
事实上 in_fact 基本上 basically 说实话 honestly
""".split()

VERBS = frozenset(WORDS[WORDS.index("更新"):WORDS.index("迟到"):2])
ADJECTIVES = frozenset(WORDS[WORDS.index("迟到")::2])
VOICES = (
    "年轻女声，语气自然", "年轻男声，平静随意", "中年女性，语速稍慢", "中年男声，随口聊天",
    "青年女声，语速稍快", "男声，自然地讲述", "女声，和朋友聊天", "年轻男声，有点犹豫",
    "年轻女性，轻松活泼", "中年男性，语气沉稳", "青年男性，语调上扬", "女声，略带疑问",
    "女声，南方口音，正常语速", "男声，带一点北方口音", "男声，四川口音，日常交谈",
    "年轻女声，略带广东口音", "年轻男声，台湾口音", "中年女声，语调平缓", "女声，普通话，略快",
    "中年男声，普通话，轻声说话", "男声，普通话，聊天语气", "女声，普通话，语速适中",
)
HAN = re.compile(r"[\u4e00-\u9fff]")
WORD = re.compile("[a-zA-Z]+")
ALLOWED = re.compile(r"[\u4e00-\u9fff，。、！？,.!? A-Za-z]+")
CONVERSATION = re.compile("我|咱|你|他|她|其实|这样|怎么|然后|觉得|真的|就是|因为|所以|大家|有没有|要不|应该|可以|想要")


def normalize(text):
    text = re.sub(r"(?<=[\u4e00-\u9fff])(?=[a-zA-Z])|(?<=[a-zA-Z])(?=[\u4e00-\u9fff])", " ", text)
    text = re.sub(r" +", " ", text).strip(" ，、,")
    return text if text.endswith(("。", "！", "？", ".", "!", "?")) else text+"。"


def substitute(words, mapping, rng):
    positions = []
    for i, w in enumerate(words):
        if not i or w not in mapping:
            continue
        left, right = "".join(words[:i]), "".join(words[i+1:])
        if not HAN.search(left):
            continue
        # Limit verb substitutions to constructions that can take an English verb.
        if w in VERBS:
            if not left.endswith(("可以", "打算", "需要", "先", "帮我", "给我", "去", "想", "要", "再", "在", "试着")):
                continue
            if not right.startswith(("了", "过", "这", "那", "一下", "一下子", "一下儿", "一遍", "一个", "一些", "我的", "你的", "我们")):
                continue
        elif w in ADJECTIVES:
            if not left.endswith(("很", "太", "蛮", "挺", "非常", "特别", "比较", "有点", "更加", "那么", "这么", "真的", "更", "也很")):
                continue
        elif not left.endswith(("的", "个", "些", "张", "家", "份", "种", "场", "款", "你", "我们", "咱们", "跟", "和", "对于",
                               "用", "到", "有", "没有", "这个", "那个", "一下", "一个", "在", "去", "找", "带", "看", "做", "很多")):
            continue
        positions.append(i)
    if not positions:
        return ""
    first = rng.choice(positions)
    others = [i for i in positions if abs(i-first) >= 2 and
              HAN.search("".join(words[min(first, i)+1:max(first, i)]))]
    chosen = {first}
    if others and rng.random() < .45:
        chosen.add(rng.choice(others))
    return normalize("".join(mapping[w] if i in chosen else w for i, w in enumerate(words)))


def make(opts):
    import jieba

    block = isolate(opts.golden, opts.ime)
    for f in (opts.panel/"clips.jsonl", opts.speech/"independent.jsonl", opts.speech/"val.jsonl"):
        for r in map(json.loads, f.open()):
            block.add_sample(r["text"])
            block.add_sample(to_simplified(r["text"]))
    dictionary = {k: v.replace("_", " ") for k, v in zip(WORDS[::2], WORDS[1::2], strict=True)}
    candidates = re.compile("|".join(sorted(dictionary, key=len, reverse=True)))
    rng = random.Random(opts.seed)
    pools, seen, stats = defaultdict(list), set(), Counter()
    with (opts.speech/"train.jsonl").open() as source:
        for r in map(json.loads, source):
            if r["lang"] != "cmn" or r["source"] not in APPROVED or r["is_synth"] or uses_qwen_asr_transcript(r):
                continue
            text = r["text"].strip()
            if not 9 <= len(text) <= 50 or not ALLOWED.fullmatch(text) or re.search(r"([，、。.,!?！？])\1|(.{2,})\2\2", text):
                continue
            if re.search(r"^([，。、！？,.!?]|嗯嗯|呃呃)|[，、,]$|([\u4e00-\u9fff]{2,4})\1|[.。！？!?].+[.。！？!?]", text):
                continue
            if text.rstrip("。,.！!？?").endswith(("因为", "所以", "但是", "的这个", "和", "一个", "的话就", "这个", "那个", "会", "就是", "有一", "比如", "我的", "了一个", "他就")):
                continue
            conversational = bool(CONVERSATION.search(text))
            if WORD.search(text):
                if r.get("text_review") == "review" or not r["is_csw"] or not re.search(r"[\u4e00-\u9fff][，, ]*[A-Za-z]{3}", text):
                    continue
                if len(WORD.findall(text)) > 4 or any(not 2 <= len(w) <= 16 or w.isupper() or not re.search("[aeiouy]", w.lower()) for w in WORD.findall(text)):
                    continue
                kind, target = "original", normalize(text)
            elif candidates.search(text):
                kind = "substitution"
                words = list(jieba.cut(text, HMM=False))
                target = substitute(words, dictionary, rng)
            else:
                continue
            if not target or not 7 <= len(HAN.findall(target)) <= 30:
                continue
            key = normalize_for_isolation(to_simplified(target))
            if key in seen:
                continue
            if block.is_leaked(target)[0] or block.is_leaked(key)[0]:
                stats["isolated"] += 1
                continue
            seen.add(key)
            terms = tuple(w.lower() for w in WORD.findall(target))
            pools[kind, conversational].append((terms, dict(text=target, origin=r["source"], origin_id=r["member"],
                                                          voice=rng.choice(VOICES), construction=kind)))
    # Cover infrequent words first. Histories and descriptions dominate the public audio.
    used, take = Counter(), []
    for group in (("original", True), ("substitution", True), ("original", False), ("substitution", False)):
        rows = pools[group]
        rng.shuffle(rows)
        freq = Counter(w for ws, _ in rows for w in ws)
        if group[0] == "original":
            rows = [row for row in rows if all(freq[w] > 1 for w in row[0])]
        rows.sort(key=lambda pair: min(freq[w] for w in pair[0]))
        print(group, len(rows), len(freq), flush=True)
        for terms, row in rows:
            if min(used[t] for t in terms) >= opts.per_word:
                continue
            used.update(terms)
            take.append(row)
            stats[group[0]] += 1
            stats["conversational"] += int(group[1])
            if len(take) == opts.limit:
                break
        if len(take) == opts.limit:
            break
    rng.shuffle(take)
    with opts.out.open("x") as dest:
        for r in take:
            print(json.dumps(r, ensure_ascii=False), file=dest)
    print("Prepared", len(take), dict(stats), len(used), "English words", flush=True)
    for r in take[:12]:
        print(r["construction"], r["text"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("golden", "ime", "speech", "panel", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--seed", type=int, default=8121)
    ap.add_argument("--per-word", type=int, default=32)
    ap.add_argument("--limit", type=int, default=25000)
    make(ap.parse_args())
