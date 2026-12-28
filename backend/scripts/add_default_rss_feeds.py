"""通过 Huntly API 批量添加精选量化与财经 RSS 订阅源。

注意: Huntly 的 updateSetting 是全量覆盖更新（缺失字段会被写为 NULL），
所以设置名称/分类时必须显式携带 subscribeUrl 与 enabled，否则订阅会"隐形"。

用法 (在 quantmind 容器内): python -m backend.scripts.add_default_rss_feeds
"""

import asyncio
from backend.services.api.routers.news import _huntly_request, _unwrap

FOLDERS = [
    "A股快讯", "宏观与监管", "量化研究", "商业科技",
    "快讯与深度", "研报", "公告监管政策", "情绪与社区", "海外",
    "产业垂直", "更多财经媒体",
]

FEEDS = [
    {"name": "同花顺 7x24直播", "url": "http://quantmind-rsshub:1200/10jqka/realtimenews", "folder": "A股快讯"},
    {"name": "财联社 7x24快讯", "url": "http://quantmind-rsshub:1200/cls/telegraph", "folder": "A股快讯"},
    {"name": "华尔街见闻 实时快讯", "url": "http://quantmind-rsshub:1200/wallstreetcn/news/global", "folder": "A股快讯"},
    {"name": "格隆汇 实时快讯", "url": "http://quantmind-rsshub:1200/gelonghui/live", "folder": "A股快讯"},
    {"name": "金十数据 实时快讯", "url": "http://quantmind-rsshub:1200/jin10/news", "folder": "A股快讯"},
    {"name": "财新网 金融监管", "url": "http://quantmind-rsshub:1200/caixin/finance/regulation", "folder": "宏观与监管"},
    {"name": "36氪 商业快讯", "url": "http://quantmind-rsshub:1200/36kr/newsflashes", "folder": "商业科技"},
    {"name": "arXiv 计算机金融预印本", "url": "http://export.arxiv.org/rss/q-fin", "folder": "量化研究"},
    {"name": "Microsoft Qlib 官方更新", "url": "https://github.com/microsoft/qlib/releases.atom", "folder": "量化研究"},
    # —— 2026-12-27 财经 RSS 补充源 ——
    # 快讯与深度
    {"name": "财联社-股市深度", "url": "http://quantmind-rsshub:1200/cls/depth/1003", "folder": "快讯与深度"},
    {"name": "财联社-要闻深度", "url": "http://quantmind-rsshub:1200/cls/depth/1000", "folder": "快讯与深度"},
    {"name": "财联社-电报加红", "url": "http://quantmind-rsshub:1200/cls/telegraph/red", "folder": "快讯与深度"},
    {"name": "财联社-看盘", "url": "http://quantmind-rsshub:1200/cls/telegraph/watch", "folder": "快讯与深度"},
    {"name": "财联社-公告", "url": "http://quantmind-rsshub:1200/cls/telegraph/announcement", "folder": "快讯与深度"},
    {"name": "第一财经-A股", "url": "http://quantmind-rsshub:1200/yicai/news/gushi", "folder": "快讯与深度"},
    {"name": "第一财经-最新", "url": "http://quantmind-rsshub:1200/yicai/latest", "folder": "快讯与深度"},
    {"name": "第一财经-简报", "url": "http://quantmind-rsshub:1200/yicai/brief", "folder": "快讯与深度"},
    # 注：以下路由已按当前 RSSHub 版本实测修正：
    #   - 证券时报改为 /stcn/article/list/{kx,yw}；e公司/研报当前版本无对应栏目
    #   - 钛媒体改为 /tmtpost/nictation
    #   - 新浪财经股票改为 /sina/finance/rollnews/2671；/sina/finance/news 已 404，
    #     其替代 /sina/finance/rollnews/2519 与存量「新浪财经－财经滚动新闻」重复，不再重复添加
    #   - 智通财经(5)、雪球热帖、人民银行沟通交流需要 Playwright/Chromium，镜像未装浏览器，暂不加入
    #   - 中证网旧栏目地址(/cs/news/{zzkx,hyzx})上游已 404，暂不加入
    {"name": "证券时报-快讯", "url": "http://quantmind-rsshub:1200/stcn/article/list/kx", "folder": "快讯与深度"},
    {"name": "证券时报-要闻", "url": "http://quantmind-rsshub:1200/stcn/article/list/yw", "folder": "快讯与深度"},
    {"name": "每经网-要闻", "url": "http://quantmind-rsshub:1200/nbd", "folder": "快讯与深度"},
    {"name": "界面新闻-财经", "url": "http://quantmind-rsshub:1200/jiemian/lists/800", "folder": "快讯与深度"},
    {"name": "界面新闻-快报", "url": "http://quantmind-rsshub:1200/jiemian/lists/4", "folder": "快讯与深度"},
    {"name": "钛媒体-快讯", "url": "http://quantmind-rsshub:1200/tmtpost/nictation", "folder": "快讯与深度"},
    {"name": "格隆汇-研报", "url": "http://quantmind-rsshub:1200/gelonghui/home/research", "folder": "快讯与深度"},
    {"name": "格隆汇-股票", "url": "http://quantmind-rsshub:1200/gelonghui/home/stock", "folder": "快讯与深度"},
    {"name": "新浪财经-股票", "url": "http://quantmind-rsshub:1200/sina/finance/rollnews/2671", "folder": "快讯与深度"},
    # 研报
    {"name": "东方财富-宏观研究", "url": "http://quantmind-rsshub:1200/eastmoney/report/macresearch", "folder": "研报"},
    {"name": "东方财富-券商晨报", "url": "http://quantmind-rsshub:1200/eastmoney/report/brokerreport", "folder": "研报"},
    {"name": "东方财富-个股研报", "url": "http://quantmind-rsshub:1200/eastmoney/report/stock", "folder": "研报"},
    {"name": "乌拉邦-策略研报", "url": "http://quantmind-rsshub:1200/ulapia/reports/strategy_research", "folder": "研报"},
    {"name": "乌拉邦-宏观研报", "url": "http://quantmind-rsshub:1200/ulapia/reports/macro_research", "folder": "研报"},
    {"name": "乌拉邦-行业研报", "url": "http://quantmind-rsshub:1200/ulapia/reports/industry_research", "folder": "研报"},
    {"name": "乌拉邦-个股研报", "url": "http://quantmind-rsshub:1200/ulapia/reports/stock_research", "folder": "研报"},
    {"name": "乌拉邦-券商晨报", "url": "http://quantmind-rsshub:1200/ulapia/reports/brokerage_news", "folder": "研报"},
    # 公告监管政策
    {"name": "北交所-本所要闻", "url": "http://quantmind-rsshub:1200/bse", "folder": "公告监管政策"},
    {"name": "北交所-法律法规", "url": "http://quantmind-rsshub:1200/bse/law_list", "folder": "公告监管政策"},
    {"name": "深交所-问询函件", "url": "http://quantmind-rsshub:1200/szse/inquire", "folder": "公告监管政策"},
    {"name": "深交所-创业板项目动态", "url": "http://quantmind-rsshub:1200/szse/projectdynamic", "folder": "公告监管政策"},
    {"name": "上交所-最新规则", "url": "http://quantmind-rsshub:1200/sse/sselawsrules/latest", "folder": "公告监管政策"},
    {"name": "国务院-最新政策", "url": "http://quantmind-rsshub:1200/gov/zhengce/zuixin", "folder": "公告监管政策"},
    {"name": "国务院-部门文件", "url": "http://quantmind-rsshub:1200/gov/zhengce/zhengceku/bmwj", "folder": "公告监管政策"},
    {"name": "国务院-国务院文件", "url": "http://quantmind-rsshub:1200/gov/zhengce/zhengceku/gwywj", "folder": "公告监管政策"},
    # 情绪与社区
    {"name": "淘股吧-精华", "url": "http://quantmind-rsshub:1200/taoguba/jinghua", "folder": "情绪与社区"},
    {"name": "淘股吧-网友点赞", "url": "http://quantmind-rsshub:1200/taoguba/dianzan", "folder": "情绪与社区"},
    {"name": "淘股吧-社区总版", "url": "http://quantmind-rsshub:1200/taoguba/zongban", "folder": "情绪与社区"},
    # 海外
    {"name": "Finviz-News", "url": "http://quantmind-rsshub:1200/finviz", "folder": "海外"},
    # —— 2026-12-27 第二批/第三批补充源 ——
    # 注：北极星光伏 4 个、智通财经研究/新股/券商、微博热搜、雪球今日话题、
    #     人民银行 2 个需要 Playwright/Chromium（镜像未装浏览器）；
    #     DT财经/麦肯锡上游 503/567，BigQuant 路由报错，首席经济学家论坛已移除，
    #     中证网旧栏目上游 404，AI财经社已停更，均暂不加入。
    #     东方财富-策略研报(/eastmoney/report/strategyreport)系统里已有未分组旧源，不重复添加。
    # 产业垂直
    {"name": "北极星风电-招标", "url": "http://quantmind-rsshub:1200/bjx/fd/zb", "folder": "产业垂直"},
    {"name": "第一财经-科技", "url": "http://quantmind-rsshub:1200/yicai/news/kechuang", "folder": "产业垂直"},
    {"name": "第一财经-汽车", "url": "http://quantmind-rsshub:1200/yicai/news/automobile", "folder": "产业垂直"},
    {"name": "第一财经-地产", "url": "http://quantmind-rsshub:1200/yicai/news/loushi", "folder": "产业垂直"},
    {"name": "第一财经-金融", "url": "http://quantmind-rsshub:1200/yicai/news/jinrong", "folder": "产业垂直"},
    {"name": "第一财经-宏观", "url": "http://quantmind-rsshub:1200/yicai/news/hongguan", "folder": "产业垂直"},
    # 更多财经媒体
    {"name": "富途牛牛-要闻", "url": "http://quantmind-rsshub:1200/futunn/main", "folder": "更多财经媒体"},
    {"name": "格隆汇-热门文章", "url": "http://quantmind-rsshub:1200/gelonghui/hot-article", "folder": "更多财经媒体"},
    {"name": "21财经-热点", "url": "http://quantmind-rsshub:1200/21caijing/channel/%E7%83%AD%E7%82%B9", "folder": "更多财经媒体"},
    {"name": "巴伦周刊中文版", "url": "http://quantmind-rsshub:1200/barronschina", "folder": "更多财经媒体"},
    # 情绪与社区
    {"name": "知乎热榜", "url": "http://quantmind-rsshub:1200/zhihu/hot", "folder": "情绪与社区"},
    {"name": "集思录-广场", "url": "http://quantmind-rsshub:1200/jisilu/explore", "folder": "情绪与社区"},
    {"name": "韭研公社-社群", "url": "http://quantmind-rsshub:1200/jiuyangongshe/community", "folder": "情绪与社区"},
    # 海外与宏观官方 RSS
    {"name": "美联储-全部新闻稿", "url": "https://www.federalreserve.gov/feeds/press_all.xml", "folder": "海外"},
    {"name": "美联储-货币政策", "url": "https://www.federalreserve.gov/feeds/press_monetary.xml", "folder": "海外"},
    {"name": "arXiv q-fin交易与微观结构", "url": "https://rss.arxiv.org/rss/q-fin.TR", "folder": "海外"},
    {"name": "arXiv q-fin组合管理", "url": "https://rss.arxiv.org/rss/q-fin.PM", "folder": "海外"},
    {"name": "arXiv q-fin统计金融", "url": "https://rss.arxiv.org/rss/q-fin.ST", "folder": "海外"},
    {"name": "arXiv q-fin风险管理", "url": "https://rss.arxiv.org/rss/q-fin.RM", "folder": "海外"},
    # 公告监管政策
    {"name": "上交所-监管问询", "url": "http://quantmind-rsshub:1200/sse/inquire", "folder": "公告监管政策"},
    {"name": "上交所-科创板项目动态", "url": "http://quantmind-rsshub:1200/sse/renewal", "folder": "公告监管政策"},
    {"name": "深交所-上市公司公告", "url": "http://quantmind-rsshub:1200/szse/notice", "folder": "公告监管政策"},
    {"name": "中国货币网-公告", "url": "http://quantmind-rsshub:1200/chinamoney", "folder": "公告监管政策"},
    {"name": "中国期货市场监控中心-通知公告", "url": "http://quantmind-rsshub:1200/cfmmc/main/noticeannouncement/cfmmcnotice", "folder": "公告监管政策"},
    {"name": "挖贝网-热门推荐", "url": "http://quantmind-rsshub:1200/wabei/hot-recommend", "folder": "公告监管政策"},
    # 研报
    {"name": "南华期货-南华指数研究日报", "url": "http://quantmind-rsshub:1200/nanhua/index-research/daily", "folder": "研报"},
    {"name": "财联社-基金深度", "url": "http://quantmind-rsshub:1200/cls/depth/1110", "folder": "研报"},
    {"name": "财联社-期货深度", "url": "http://quantmind-rsshub:1200/cls/depth/1124", "folder": "研报"},
    {"name": "财联社-科创深度", "url": "http://quantmind-rsshub:1200/cls/depth/1111", "folder": "研报"},
]


async def ensure_folders() -> dict[str, int]:
    """创建分类并返回 名称->id 映射，任何失败都显式报错。"""
    r = await _huntly_request("GET", "/api/setting/folder/all")
    if r.status_code != 200:
        raise RuntimeError(f"获取分类列表失败 HTTP {r.status_code}: {r.text[:200]}")
    folder_map = {}
    for f in _unwrap(r.json()) or []:
        if isinstance(f, dict) and f.get("id") is not None and f.get("name"):
            folder_map[f["name"]] = f["id"]

    for name in FOLDERS:
        if name in folder_map:
            continue
        r = await _huntly_request("POST", "/api/setting/folder/save", json={"name": name})
        if r.status_code != 200:
            raise RuntimeError(f"创建分类「{name}」失败 HTTP {r.status_code}: {r.text[:200]}")
        created = _unwrap(r.json()) or {}
        if not isinstance(created, dict) or created.get("id") is None:
            raise RuntimeError(f"创建分类「{name}」响应缺少 id: {r.text[:200]}")
        folder_map[name] = created["id"]
        print(f"✓ 创建分类「{name}」(ID: {created['id']})")
    print(f"分类映射表: {folder_map}")
    return folder_map


async def add_feeds():
    print("=== 开始批量添加精选 RSS 订阅源 ===")
    folder_map = await ensure_folders()

    ok = fail = skip = 0
    for feed in FEEDS:
        label = f"{feed['name']} ({feed['url']})"
        try:
            r = await _huntly_request(
                "POST", "/api/setting/feeds/follow",
                params={"subscribeUrl": feed["url"]})
            if r.status_code != 200:
                raise RuntimeError(f"follow HTTP {r.status_code}: {r.text[:150]}")
            follow_data = _unwrap(r.json()) or {}
            conn_id = follow_data.get("id") or follow_data.get("connectorId")
            if not conn_id:
                print(f"- 已存在或响应异常，跳过: {label} → {str(follow_data)[:150]}")
                skip += 1
                continue

            # 全量字段覆盖: 缺失字段会被 Huntly 置 NULL
            u = await _huntly_request(
                "POST", "/api/setting/feeds/updateSetting",
                json={
                    "connectorId": conn_id,
                    "subscribeUrl": feed["url"],
                    "enabled": True,
                    "crawlFullContent": False,
                    "name": feed["name"],
                    "folderId": folder_map.get(feed["folder"]),
                })
            if u.status_code != 200:
                raise RuntimeError(f"updateSetting HTTP {u.status_code}: {u.text[:150]}")
            print(f"  ✓ 已添加: {feed['name']} (ID: {conn_id}, 分类: {feed['folder']})")
            ok += 1
        except Exception as exc:
            print(f"  ✗ 添加失败 {label}: {exc}")
            fail += 1

    print(f"=== 批量添加完成: 成功 {ok}, 跳过 {skip}, 失败 {fail} ===")
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(add_feeds())
