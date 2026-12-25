/* Spinarc v1.0 — Trilingual (日本語 / English / 中文) Real-World Operational Scenarios & UI Copy */
(function (root) {
  "use strict";

  const UI_STRINGS = {
    ja: {
      htmlLang: "ja",
      pageTitle: "Spinarc — 実業務ツール＆意図ルーティング体験（日本語 / English / 中文）",
      brandBadge: "v1.0 · Apache-2.0 · C++17 WASM SIMD128",
      navDemo: "実業務ライブ体験",
      navScenarios: "6つの導入現場",
      navCode: "30秒で導入",
      heroEyebrow: "GPU不要 · 外部API通信ゼロ · 8.28 MiB 単一辞書 · ブラウザ内C++17実機稼働中",
      heroTitle: "人間の「言い直し・未知の型番・業務外雑談」を数マイクロ秒で捌く実業務＆ゲームNPCルーター",
      heroLead:
        "顧客・現場スタッフ・ゲームプレイヤーの自由入力は綺麗ではありません。話の途中での言い直し、辞書にない新商品の型番やアイテムID、1文に複数の依頼、世界観や業務から外れた雑談——Spinarcは巨大なGPUモデルやLLMを毎回呼ぶ前に、CPU 1コア数マイクロ秒で「即時実行（DIRECT）」「厳選候補のみLLM連携（SHORTLIST）」「範囲外ブロック（ABSTAIN）」を判定します。",
      kpiEngineLbl: "稼働中の実機エンジン",
      kpiModelLbl: "辞書サイズ（日・英・中 共通）",
      kpiLatencyLbl: "直近の判定時間（ブラウザ実測）",
      kpiPrivacyLbl: "外部サーバー送信データ",
      kpiPrivacyVal: "0 Bytes（完全ローカル）",
      loadingModel: "8.28 MiB 辞書をブラウザに展開中...",
      readyEngine: "C++17 WASM SIMD128 稼働中",
      scenarioHeading: "1. シナリオを選ぶ（実業務5現場 ＋ 自由入力ゲームNPC）",
      scenarioSub: "タブを切り替えると、その現場の業務ツール一覧とサンプル発話がブラウザ内のC++17ルーターに即座にロードされます。",
      presetsLabel: "現場でよくある発話をワンクリックで試す：",
      shadowToggleLbl: "未知識別子補完（Lexical Shadow）",
      shadowOn: "ON（新語・型番を自動補完）",
      shadowOff: "OFF（8.28 MiB 基本辞書のみ）",
      gateLbl: "業務外ブロック方式：",
      gateEnergy: "Energy（汎用・推奨）",
      gateProto: "Prototype（角度一致）",
      gateBonf: "Bonferroni（二重厳格ゲート）",
      inputPlaceholder: "自由に入力して試せます（言い直し、型番、複合依頼、業務外の雑談など）...",
      routeBtn: "判定する",
      decisionCardTitle: "リアルタイム判定結果（C++17 WASM 実測）",
      actionDirectTitle: "DIRECT — LLM不要・即時自動実行",
      actionDirectDesc: "引数不要の安全な照会ツールに十分な確信度で一致しました。LLM呼び出しコスト・遅延ゼロで即座にAPIを実行できます。",
      actionShortlistTitle: "SHORTLIST — 厳選ツールのみLLMへ連携",
      actionShortlistDesc: "全ツール定義をLLMに渡す代わりに、必要な候補だけに絞り込んでプロンプトトークンと誤呼び出しを削減します。",
      actionAbstainTitle: "ABSTAIN — 業務外として安全にブロック",
      actionAbstainDesc: "登録されたどの業務ツールにも該当しない発話です。LLMトークンを消費する前にフロントで安全に棄却・定型案内へ回せます。",
      tokenSavedLabel: "LLMプロンプト定義削減率",
      llmBypassValue: "100% 削減（LLMバイパス）",
      guardsHeading: "作動した安全ガード・判定理由：",
      guardRequiresArgs: "引数抽出・状態変更ガード（自動実行せずLLMに引数抽出を委譲）",
      guardSameTypeArgs: "同型引数入替ガード（送金元・送金先などの取り違え防止）",
      guardNegation: "否定指示ガード（「〜しないで」を検知し自動実行を強制ブロック）",
      guardOutOfScope: "業務外検知ゲート（スコープ閾値未満のため安全に棄却）",
      guardLowConf: "リスク制御エスカレーション（確信度が自動実行基準未満のためLLM確認へ）",
      guardWarmup: "監査ウォームアップ中（十分な監査件数に達するまで安全側へ連携）",
      guardDirectOk: "全安全ガード通過（引数不要・高確信度のため即時実行可能）",
      allToolsHeading: "登録ツール全件のスコア内訳（緑＝選出 / グレー＝除外）",
      selectedTag: "選出",
      prunedTag: "除外",
      directTag: "即時実行",
      clausesHeading: "複合依頼の自動分解（Multi-Clause モード）",
      clausesDesc: "1つの発話に含まれる複数の用件を節ごとに分解し、必要なツールを漏れなく合算します：",
      clausesUnionLbl: "合算ショートリスト：",
      opsCardTitle: "現場での 1-Shot 追加学習 ＆ 即時忘却（再学習ゼロ）",
      opsCardDesc:
        "GPUでの再学習やモデル再ビルドは不要です。現場特有の言い回しや新設窓口を1文教えるだけでミリ秒未満で即座に反映され、誤登録や個人情報を含む発話は1クリックで完全消去（Unlearn）できます。",
      sampleTeachBtn: "💡 この現場の追加フレーズ例を入力",
      teachPlaceholder: "現場で追加したい言い回しや社内用語を入力...",
      teachBtn: "+ 1-Shot 学習",
      resetScenarioBtn: "初期状態に戻す",
      learnedListHeading: "現場で追加した学習レコード（削除すると即座に忘却されます）",
      noLearnedYet: "まだ追加レコードはありません。上のボタンから現場フレーズを1件教えてみてください。",
      unlearnBtn: "即時忘却 (Unlearn)",
      certBannerPrefix: "直近のオンライン更新：",
      codeSectionTitle: "2. 既存のエージェントや業務システムへ30秒で組み込む",
      codeSectionSub: "ランタイム依存ライブラリはゼロ（NumPy・PyTorch・GPU一切不要）。8.28 MiBの学習済み辞書が同梱されています。",
      pythonTab: "Python（pip / uv ゼロ依存）",
      cppTab: "C++17（ヘッダオンリー）",
      npcDialogHeading: "ゲーム内NPC応答プレビュー ＆ 発火エンジンイベント",
      npcNextLineBtn: "🎲 別パターンの台詞",
      npcEngineHookLbl: "C++ Engine Dispatch:",
      telemetryRow: "Cuckoo参照ヒット: {hits} / {features} 特徴 · エネルギー E={energy} (閾値 {emin}) · 半径 R={radius}"
    },
    en: {
      htmlLang: "en",
      pageTitle: "Spinarc — Real-World Operational Tool & Intent Routing (JA / EN / ZH)",
      brandBadge: "v1.0 · Apache-2.0 · C++17 WASM SIMD128",
      navDemo: "Live Workplace Demo",
      navScenarios: "6 Live Scenarios",
      navCode: "30-Sec Integration",
      heroEyebrow: "Zero GPU · Zero External API Calls · Single 8.28 MiB Table · Live In-Browser C++17 WASM",
      heroTitle: "Route Messy Human & Player Input in Microseconds — Before Burning LLM Tokens",
      heroLead:
        "Real customers, staff, and game players change their minds mid-sentence, mention brand-new SKUs or item IDs never seen during training, bundle two requests into one line, or type immersion-breaking off-topic prompts. Spinarc triages every turn in microseconds on one CPU core into DIRECT execution, a pruned SHORTLIST, or safe ABSTAIN.",
      kpiEngineLbl: "Live Runtime Engine",
      kpiModelLbl: "Shared Model Size (JA/EN/ZH)",
      kpiLatencyLbl: "Last Route Time (Measured Live)",
      kpiPrivacyLbl: "Data Sent to Servers",
      kpiPrivacyVal: "0 Bytes (100% Client CPU)",
      loadingModel: "Unpacking 8.28 MiB table in browser...",
      readyEngine: "C++17 WASM SIMD128 Active",
      scenarioHeading: "1. Choose a Live Scenario (5 Business Workflows + Free-Text Game NPC)",
      scenarioSub: "Switching tabs loads that workplace's live tool catalog and support phrases directly into the in-browser C++17 router.",
      presetsLabel: "Try realistic human utterances with one click:",
      shadowToggleLbl: "Unseen ID Boost (Lexical Shadow)",
      shadowOn: "ON (Resolves new SKUs & error codes)",
      shadowOff: "OFF (Base 8.28 MiB table only)",
      gateLbl: "Out-of-Scope Gate:",
      gateEnergy: "Energy (Broad default)",
      gateProto: "Prototype (Directional cosine)",
      gateBonf: "Bonferroni (Strict dual gate)",
      inputPlaceholder: "Type any request (mid-sentence corrections, SKU codes, compound tasks, off-topic chat)...",
      routeBtn: "Route Now",
      decisionCardTitle: "Live Triage Decision (Measured in C++17 WASM)",
      actionDirectTitle: "DIRECT — Instant Execution (Zero LLM Cost)",
      actionDirectDesc: "Matched a safe, zero-argument read tool above the risk-controlled confidence threshold. Execute immediately without calling an LLM.",
      actionShortlistTitle: "SHORTLIST — Pruned Candidate Schemas for LLM",
      actionShortlistDesc: "Instead of stuffing dozens of tool schemas into every prompt, Spinarc hands the LLM only the relevant tools.",
      actionAbstainTitle: "ABSTAIN — Out-of-Scope Request Blocked Safely",
      actionAbstainDesc: "Outside this workplace's tool catalog. Rejected in microseconds before spending LLM tokens or risking hallucinated tool calls.",
      tokenSavedLabel: "Prompt Schema Reduction",
      llmBypassValue: "100% Saved (LLM Bypassed)",
      guardsHeading: "Active Safety Guardrails & Triage Reason:",
      guardRequiresArgs: "Parameter / State-Mutation Guard (delegates argument extraction to LLM)",
      guardSameTypeArgs: "Swappable-Argument / Converse Guard (prevents direction or party mix-ups)",
      guardNegation: "Negation Directive Guard (detected 'don't / instead' — blocks auto-execution)",
      guardOutOfScope: "Scope Rejection Gate (below calibrated in-scope threshold)",
      guardLowConf: "Conformal Risk Escalation (confidence below auto-run bar; handed to LLM)",
      guardWarmup: "Audit Warm-Up Guard (escalates until risk controller accumulates enough audits)",
      guardDirectOk: "All Safety Guards Cleared (zero-arg read tool above risk threshold)",
      allToolsHeading: "Full Workplace Catalog Breakdown (Green = Kept / Gray = Pruned)",
      selectedTag: "KEPT",
      prunedTag: "PRUNED",
      directTag: "DIRECT",
      clausesHeading: "Multi-Clause Compound Decomposition",
      clausesDesc: "Splits multi-part requests into sub-clauses and takes the conformal union so secondary tasks are never dropped:",
      clausesUnionLbl: "Combined Tool Shortlist:",
      opsCardTitle: "On-Site 1-Shot Teaching & Instant Record Erasure",
      opsCardDesc:
        "No GPU retraining or table rebuilds. Teach local workplace phrasing in < 1 ms with one example, and erase mis-logged or privacy-sensitive utterances in one click with a mathematical optimality certificate.",
      sampleTeachBtn: "💡 Fill Sample Workplace Phrase",
      teachPlaceholder: "Enter a new local phrase or internal shorthand to teach...",
      teachBtn: "+ 1-Shot Teach",
      resetScenarioBtn: "Reset Scenario",
      learnedListHeading: "On-Site Taught Records (Click Unlearn for drift-free erasure)",
      noLearnedYet: "No custom records taught yet. Click the sample button above to teach a new phrase live.",
      unlearnBtn: "Unlearn Record",
      certBannerPrefix: "Last online update:",
      codeSectionTitle: "2. Drop Into Your Agent or Gateway in 30 Seconds",
      codeSectionSub: "Zero runtime dependencies (no PyTorch, no NumPy, no GPU). Ships with the 8.28 MiB table built in.",
      pythonTab: "Python (pip / uv zero-dep)",
      cppTab: "C++17 (Header-Only)",
      npcDialogHeading: "Live In-Game NPC Reaction & Engine Event Hook",
      npcNextLineBtn: "🎲 Next Dialogue Line",
      npcEngineHookLbl: "C++ Engine Dispatch:",
      telemetryRow: "Cuckoo hits: {hits} / {features} features · Energy E={energy} (min {emin}) · Radius R={radius}"
    },
    zh: {
      htmlLang: "zh-CN",
      pageTitle: "Spinarc — 真实业务工具与意图路由实时体验（日本語 / English / 中文）",
      brandBadge: "v1.0 · Apache-2.0 · C++17 WASM SIMD128",
      navDemo: "真实业务实时体验",
      navScenarios: "6大落地场景",
      navCode: "30秒极速接入",
      heroEyebrow: "无需GPU · 零外部API通信 · 8.28 MiB 单一词表 · 浏览器原生C++17实时运行",
      heroTitle: "在调用大模型前，用数微秒精准处理真实业务与游戏NPC自由对话路由",
      heroLead:
        "真实客户、一线员工与游戏玩家的自由输入充满口语改口（“不对，算了还是…”）、未见过的新商品SKU或道具ID、一句话多项指令，以及脱离业务或游戏世界观的闲聊。Spinarc 在单核CPU上仅用数微秒即可完成「免LLM直连触发（DIRECT）」「精选候选交由LLM（SHORTLIST）」或「破防/无关输入安全拦截（ABSTAIN）」。",
      kpiEngineLbl: "当前运行实机引擎",
      kpiModelLbl: "内置词表体积（日/英/中通用）",
      kpiLatencyLbl: "最近一次路由耗时（浏览器实测）",
      kpiPrivacyLbl: "上传至外部服务器数据",
      kpiPrivacyVal: "0 Bytes（100%本地运行）",
      loadingModel: "正在浏览器内解压 8.28 MiB 词表...",
      readyEngine: "C++17 WASM SIMD128 已就绪",
      scenarioHeading: "1. 选择实时体验场景（5大企业工作流 ＋ 自由输入游戏NPC）",
      scenarioSub: "切换场景标签后，浏览器内的 C++17 路由器会在数毫秒内即时挂载该岗位的业务工具目录与示例语料。",
      presetsLabel: "一键体验一线真实口语表达：",
      shadowToggleLbl: "未知编码补全（Lexical Shadow）",
      shadowOn: "开启（精准区分新SKU与内部故障码）",
      shadowOff: "关闭（仅使用 8.28 MiB 基础词表）",
      gateLbl: "业务外拦截门控：",
      gateEnergy: "Energy（通用推荐）",
      gateProto: "Prototype（原型余弦）",
      gateBonf: "Bonferroni（双重严格门控）",
      inputPlaceholder: "自由输入任何真实表达（中途改口、物料编码、复合多任务、无关闲聊等）...",
      routeBtn: "立即判定",
      decisionCardTitle: "实时路由分诊结果（C++17 WASM 实测）",
      actionDirectTitle: "DIRECT — 免大模型・微秒级直连执行",
      actionDirectDesc: "高置信度命中无参数只读查询工具，且通过全部安全护栏，可直接调用后端接口，大模型Token与延迟100%归零。",
      actionShortlistTitle: "SHORTLIST — 仅将精选工具Schema传给大模型",
      actionShortlistDesc: "无需把几十个工具定义全部塞进提示词，仅向大模型提供筛出的极少数候选工具，大幅压缩Token并防止误调用。",
      actionAbstainTitle: "ABSTAIN — 业务无关请求・前置安全拦截",
      actionAbstainDesc: "不属于当前业务工具范围。在消耗大模型Token或触发幻觉调用之前，在网关侧微秒级安全拦截。",
      tokenSavedLabel: "提示词工具Schema精简率",
      llmBypassValue: "100% 节省（免调用LLM）",
      guardsHeading: "已触发的业务安全护栏与判定依据：",
      guardRequiresArgs: "参数提取/状态变更护栏（需大模型提取参数，禁止盲目直连执行）",
      guardSameTypeArgs: "双向逆操作/同型参数护栏（防止转账与收款等方向混淆）",
      guardNegation: "否定指令护栏（检测到“不要/而不是”，强制拦截自动直连执行）",
      guardOutOfScope: "超范围拦截门控（低于校准作用域阈值，安全拒识）",
      guardLowConf: "风险控制升级（置信度未达直连阈值，交由大模型确认）",
      guardWarmup: "审计预热保护（累计足够审计样本前保持保守升级）",
      guardDirectOk: "全部安全护栏通过（无参数安全查询，满足风险上限直连执行）",
      allToolsHeading: "当前岗位全部工具得分分布（绿色＝入选 / 灰色＝剔除）",
      selectedTag: "入选",
      prunedTag: "剔除",
      directTag: "直连执行",
      clausesHeading: "复合多任务自动拆解（Multi-Clause 模式）",
      clausesDesc: "自动将一句话中的多项诉求按分句拆解，并合并候选工具集，确保第二项诉求不漏单：",
      clausesUnionLbl: "合并候选工具集：",
      opsCardTitle: "一线现场 1-Shot 即时学习 ＆ 无痕遗忘（零重训）",
      opsCardDesc:
        "无需GPU重新训练或重编译词表。现场输入1条业务新说法或内部简称，亚毫秒级即时生效；录入错误或含隐私的语料可一键无痕擦除（Unlearn），并输出严格收敛误差证书。",
      sampleTeachBtn: "💡 填入本场景现场新增说法示例",
      teachPlaceholder: "输入需要现场补充的口语说法或内部简称...",
      teachBtn: "+ 1-Shot 学习",
      resetScenarioBtn: "重置当前场景",
      learnedListHeading: "现场新增学习记录（点击擦除即可零漂移遗忘）",
      noLearnedYet: "暂无现场新增记录。点击上方示例按钮即可体验亚毫秒级 1-Shot 学习。",
      unlearnBtn: "即时擦除 (Unlearn)",
      certBannerPrefix: "最近一次在线更新：",
      codeSectionTitle: "2. 30秒接入现有 Agent 或微服务网关",
      codeSectionSub: "零运行时第三方依赖（无需 PyTorch、NumPy 或 GPU），安装包已内置 8.28 MiB 预蒸馏词表。",
      pythonTab: "Python（pip / uv 零依赖）",
      cppTab: "C++17（纯头文件引入）",
      npcDialogHeading: "游戏内 NPC 实时台词响应 ＆ 引擎事件钩子",
      npcNextLineBtn: "🎲 换一句角色台词",
      npcEngineHookLbl: "C++ Engine Dispatch:",
      telemetryRow: "Cuckoo命中: {hits} / {features} 特征 · 能量 E={energy} (阈值 {emin}) · 半径 R={radius}"
    }
  };

  // Route flags matching spinarc.h:
  // kSameTypeArgs = 1, kRequiresArgs = 2
  const SCENARIOS = [
    {
      id: "ecommerce",
      icon: "📦",
      defaultShadow: true,
      defaultGate: 2, // energy
      badge: { ja: "EC・倉庫物流", en: "E-Commerce & Logistics", zh: "电商与仓储物流" },
      title: {
        ja: "ECカスタマーサポート＆倉庫SKU在庫照会",
        en: "E-Commerce Customer Support & Live Warehouse SKUs",
        zh: "电商客服中心与实时仓库SKU库存查询"
      },
      summary: {
        ja: "配送追跡の即時自動応答（DIRECT）、顧客の途中の言い直し（「住所変更…あ、やっぱり返品」）、事前辞書に存在しない新商品ロット型番（SKU_ZX9088 vs SKU_ZX9041）の自動識別、野球雑談のブロックを実演します。",
        en: "Demonstrates zero-LLM DIRECT shipment status, mid-sentence customer self-corrections ('change address — wait no, cancel and refund'), zero-retraining disambiguation of brand-new product SKUs (SKU_ZX9088 vs SKU_ZX9041 — toggle Lexical Shadow OFF/ON!), and off-topic blocking.",
        zh: "演示物流查询免LLM直连响应（DIRECT）、顾客中途改口（“改地址——不对，算了直接退货退款”）、零重训精准区分未见过的新商品批次编码（SKU_ZX9088 与 SKU_ZX9041，可开关 Lexical Shadow 对比！），以及无关体育闲聊拦截。"
      },
      sampleTeach: {
        toolKey: "cancel_refund",
        text: {
          ja: "箱を開けたら画面が割れていたので初期不良で返品したい",
          en: "Opened the box and the screen was cracked — need a DOA return",
          zh: "刚拆箱发现屏幕碎了，我要申请质量问题退货换新"
        }
      },
      tools: [
        {
          key: "track_shipment",
          flags: 0,
          converseOf: -1,
          label: { ja: "配送状況・荷物追跡（即時照会）", en: "Track Latest Order Shipment", zh: "查询最新订单物流轨迹（直连）" },
          desc: {
            ja: "直近の注文の配送状況・現在の荷物位置・お届け予定時刻を照会する",
            en: "Check latest order delivery status, package tracking location, and estimated arrival time",
            zh: "查询最近一笔订单的物流配送进度、快递当前位置与预计送达时间"
          },
          examples: {
            ja: [
              "直近の注文の配送状況を教えて",
              "頼んだ荷物が今どこにあるか追跡したい",
              "今日届く予定の宅配便の配達状況を確認して"
            ],
            en: [
              "Where is my latest order shipment right now?",
              "Check the delivery tracking status of my package",
              "When will my recent order arrive today?"
            ],
            zh: [
              "帮我查一下最近一笔订单现在的物流配送进度",
              "我买的包裹现在寄到哪里了？看一下快递轨迹",
              "查一下我昨天下的订单今天几点能送到"
            ]
          }
        },
        {
          key: "cancel_refund",
          flags: 2,
          converseOf: -1,
          label: { ja: "注文キャンセル・返品・返金手続き", en: "Cancel Order & Process Refund", zh: "取消订单・退货标签与原路退款" },
          desc: {
            ja: "注文のキャンセル、返品用配送ラベルの発行、および決済手段への返金処理を行う",
            en: "Cancel an order, generate a return shipping label, and issue a payment refund",
            zh: "取消客户订单、生成退货物流面单并办理货款原路退回"
          },
          examples: {
            ja: [
              "昨日注文した商品をキャンセルして返金してください",
              "サイズが合わなかったので返品ラベルを発行して返金してほしい",
              "間違えて2個頼んでしまったので注文を取り消したい"
            ],
            en: [
              "Cancel the order I placed yesterday and refund my card",
              "The size didn't fit, please issue a return label and refund me",
              "I ordered by mistake and want to cancel my purchase for a refund"
            ],
            zh: [
              "请帮我取消昨天下的订单并办理原路退款",
              "尺码买错了，帮我生成退货面单并退回货款",
              "我不小心重复下单了，想取消订单退款"
            ]
          }
        },
        {
          key: "change_address",
          flags: 2,
          converseOf: -1,
          label: { ja: "お届け先住所・配達日時の変更", en: "Change Delivery Address / Window", zh: "修改收货地址与配送时间段" },
          desc: {
            ja: "発送前の注文のお届け先住所や配達希望時間帯を変更する",
            en: "Update the shipping street address or delivery time slot for an unshipped order",
            zh: "修改未发货订单的收货详细地址或预约送货上门时间段"
          },
          examples: {
            ja: [
              "お届け先の住所を引っ越し先の新しい自宅に変更したい",
              "明日の配達時間を19時以降の夜間枠に変更してください",
              "配送先を自宅からオフィスの住所へ切り替えたい"
            ],
            en: [
              "Update my shipping address to my new apartment before it ships",
              "Change tomorrow's delivery window to after 7 PM",
              "Switch the delivery destination from home to my office address"
            ],
            zh: [
              "我想把未发货订单的收货地址改成新搬家的地址",
              "把明天的送货上门时间改成晚上七点以后",
              "帮我把收件地址从家里改到公司前台"
            ]
          }
        },
        {
          key: "reissue_invoice",
          flags: 2,
          converseOf: -1,
          label: { ja: "インボイス適格請求書・領収書PDF再発行", en: "Reissue Tax Invoice / Receipt PDF", zh: "重新开具电子增值税发票PDF" },
          desc: {
            ja: "経理精算用のインボイス適格請求書および領収書PDFを宛名指定で再発行する",
            en: "Generate and download a PDF tax invoice or official payment receipt for accounting",
            zh: "按公司抬头重新开具并下载电子增值税发票与付款收据PDF"
          },
          examples: {
            ja: [
              "会社の経費精算に使うので領収書PDFを再発行してダウンロードしたい",
              "インボイス登録番号入りの適格請求書を発行してください",
              "先月購入した分の領収書を法人名義で出してください"
            ],
            en: [
              "Reissue the PDF tax invoice for my company expense report",
              "Download an official payment receipt with our corporate VAT number",
              "Please send me a duplicate PDF receipt for last month's order"
            ],
            zh: [
              "公司财务报销需要，请帮我重新开具电子增值税发票PDF",
              "下载一份带公司税号抬头的正式电子发票凭证",
              "补开一下上个月采购订单的PDF收据和发票"
            ]
          }
        },
        {
          key: "stock_zx9041",
          flags: 2,
          converseOf: -1,
          label: { ja: "倉庫在庫照会：型番 SKU_ZX9041", en: "Warehouse Stock: SKU_ZX9041", zh: "仓库现货查询：物料 SKU_ZX9041" },
          desc: {
            ja: "型番 SKU_ZX9041 の全国倉庫リアルタイム在庫数と次回入荷納期を照会する",
            en: "Query live warehouse unit inventory and restock lead time for product SKU_ZX9041",
            zh: "查询物料编码 SKU_ZX9041 的全国仓库实时现货数量与下次补货交期"
          },
          examples: {
            ja: [
              "型番 SKU_ZX9041 の現在の倉庫在庫と次回入荷予定を調べて",
              "SKU_ZX9041 が即納可能か倉庫の引き当て可能数を確認して",
              "店舗補充用に SKU_ZX9041 の在庫残数を教えて"
            ],
            en: [
              "Check current warehouse stock and restock lead time for SKU_ZX9041",
              "How many units of SKU_ZX9041 are ready for immediate warehouse dispatch?",
              "Verify regional warehouse inventory count for SKU_ZX9041"
            ],
            zh: [
              "马上查一下物料 SKU_ZX9041 现在的仓库现货库存和补货交期",
              "看看编码 SKU_ZX9041 仓库还有多少台可以当天发货",
              "核实一下门店补货用的 SKU_ZX9041 实时库存数量"
            ]
          }
        },
        {
          key: "stock_zx9088",
          flags: 2,
          converseOf: -1,
          label: { ja: "倉庫在庫照会：型番 SKU_ZX9088", en: "Warehouse Stock: SKU_ZX9088", zh: "仓库现货查询：物料 SKU_ZX9088" },
          desc: {
            ja: "型番 SKU_ZX9088 の全国倉庫リアルタイム在庫数と次回入荷納期を照会する",
            en: "Query live warehouse unit inventory and restock lead time for product SKU_ZX9088",
            zh: "查询物料编码 SKU_ZX9088 的全国仓库实时现货数量与下次补货交期"
          },
          examples: {
            ja: [
              "型番 SKU_ZX9088 の現在の倉庫在庫と次回入荷予定を調べて",
              "SKU_ZX9088 が即納可能か倉庫の引き当て可能数を確認して",
              "店舗補充用に SKU_ZX9088 の在庫残数を教えて"
            ],
            en: [
              "Check current warehouse stock and restock lead time for SKU_ZX9088",
              "How many units of SKU_ZX9088 are ready for immediate warehouse dispatch?",
              "Verify regional warehouse inventory count for SKU_ZX9088"
            ],
            zh: [
              "马上查一下物料 SKU_ZX9088 现在的仓库现货库存和补货交期",
              "看看编码 SKU_ZX9088 仓库还有多少台可以当天发货",
              "核实一下门店补货用的 SKU_ZX9088 实时库存数量"
            ]
          }
        }
      ],
      presets: {
        ja: [
          { tag: "⚡ 即時応答 DIRECT", text: "直近の注文の配送状況を教えて", expectAction: "DIRECT", expectTop: "track_shipment" },
          { tag: "🔄 途中の言い直し", text: "お届け先の住所をオフィスに変更したい——あ、やっぱり注文をキャンセルして返金してください", expectAction: "SHORTLIST", expectTop: "cancel_refund" },
          { tag: "🏷️ 未知型番 SKU_ZX9088", text: "型番 SKU_ZX9088 の現在の倉庫在庫と次回入荷予定を調べて", expectAction: "SHORTLIST", expectTop: "stock_zx9088", shadowDemo: true },
          { tag: "🔗 2件同時の複合依頼", text: "直近の注文の配送状況を確認して、それから会社の経費精算用に領収書PDFを再発行して", expectClauses: ["track_shipment", "reissue_invoice"] },
          { tag: "🛡️ 業務外の雑談ブロック", text: "昨日のプロ野球のオールスター戦のスコアとホームラン王を教えて", expectAction: "ABSTAIN" }
        ],
        en: [
          { tag: "⚡ Zero-LLM DIRECT", text: "Where is my latest order shipment right now?", expectAction: "DIRECT", expectTop: "track_shipment" },
          { tag: "🔄 Mid-Sentence Correction", text: "Update my shipping address to my office — wait no, actually cancel the order and refund my card", expectAction: "SHORTLIST", expectTop: "cancel_refund" },
          { tag: "🏷️ Unseen SKU_ZX9088", text: "Check current warehouse stock and restock lead time for SKU_ZX9088", expectAction: "SHORTLIST", expectTop: "stock_zx9088", shadowDemo: true },
          { tag: "🔗 2-Task Compound", text: "Check my latest order delivery status and then reissue the PDF tax invoice for accounting", expectClauses: ["track_shipment", "reissue_invoice"] },
          { tag: "🛡️ Off-Topic Blocked", text: "Who won the Champions League semifinal match last night and who scored?", expectAction: "ABSTAIN" }
        ],
        zh: [
          { tag: "⚡ 免LLM直连 DIRECT", text: "帮我查一下最近一笔订单现在的物流配送进度", expectAction: "DIRECT", expectTop: "track_shipment" },
          { tag: "🔄 口语中途改口", text: "我想把收货地址改到公司前台——不对，算了还是直接取消订单并办理原路退款吧", expectAction: "SHORTLIST", expectTop: "cancel_refund" },
          { tag: "🏷️ 未知物料 SKU_ZX9088", text: "马上查一下物料 SKU_ZX9088 现在的仓库现货库存和补货交期", expectAction: "SHORTLIST", expectTop: "stock_zx9088", shadowDemo: true },
          { tag: "🔗 一句话两项诉求", text: "先查一下最近一笔订单的物流配送进度，然后帮我重新开具电子增值税发票PDF", expectClauses: ["track_shipment", "reissue_invoice"] },
          { tag: "🛡️ 无关闲聊拦截", text: "今天晚上在家做红烧肉应该放多少冰糖和老抽酱油比较好？", expectAction: "ABSTAIN" }
        ]
      }
    },

    {
      id: "banking",
      icon: "🏦",
      defaultShadow: true,
      defaultGate: 2,
      badge: { ja: "金融・決済ゲートウェイ", en: "Banking & Payment Ops", zh: "银行支付与风控网关" },
      title: {
        ja: "銀行・法人カード決済＆誤実行防止ガードレール",
        en: "Banking & Corporate Card Operations with Safety Guardrails",
        zh: "企业银行与信用卡风控网关（防误触护栏）"
      },
      summary: {
        ja: "残高照会や為替レートはLLM抜きでマイクロ秒応答（DIRECT）しつつ、「送金しないで残高だけ見て」という否定指示や「送金⇔請求」の逆方向ペア、不正利用時のカード緊急停止は安全ガードで確実に保護します。",
        en: "Answers balance & FX rate checks via zero-LLM DIRECT execution, while enforcing hard structural guardrails on negated instructions ('Don't wire money, just check balance'), send/request converse pairs, and urgent card freezes.",
        zh: "余额与实时汇率查询免大模型微秒级直连（DIRECT）；同时对否定指令（“不要转账，先查余额”）、汇款与收款逆向操作对、信用卡盗刷紧急冻结实施严格安全护栏保护。"
      },
      sampleTeach: {
        toolKey: "freeze_card",
        text: {
          ja: "タクシーに財布ごと法人カードを置き忘れたのですぐ止めたい",
          en: "Left my wallet with my corporate card in a taxi — lock it right now",
          zh: "把装有公司信用卡的钱包落在出租车上了，赶紧帮我锁卡"
        }
      },
      tools: [
        {
          key: "check_balance",
          flags: 0,
          converseOf: -1,
          label: { ja: "口座残高・カード利用可能枠照会（即時）", en: "Check Account & Card Balance", zh: "查询银行账户与信用卡可用余额" },
          desc: {
            ja: "普通預金口座の現在残高および法人クレジットカードの利用可能枠を即時照会する",
            en: "Check current checking account balance and corporate credit card available credit",
            zh: "实时查询银行活期账户余额与企业信用卡当前可用额度"
          },
          examples: {
            ja: [
              "現在の普通預金口座の残高とカード利用可能枠を見せて",
              "口座に今いくら残高があるか確認したい",
              "法人カードの残り利用可能枠と口座残高を教えて"
            ],
            en: [
              "Show my current checking account and card available balance",
              "How much money is in my bank checking account right now?",
              "Check my remaining corporate credit card balance"
            ],
            zh: [
              "查看我当前的银行账户和信用卡可用余额",
              "帮我查一下公司活期账户里现在还有多少可用资金余额",
              "看一下我的企业信用卡当前剩余可用额度"
            ]
          }
        },
        {
          key: "send_money",
          flags: 3, // kSameTypeArgs | kRequiresArgs
          converseOf: -1,
          label: { ja: "銀行振込・送金の実行", en: "Send / Wire Money Transfer", zh: "发起银行汇款与跨行转账" },
          desc: {
            ja: "指定した受取人の銀行口座へ資金を振り込み・送金する",
            en: "Wire or transfer funds from your account to a recipient bank account",
            zh: "向指定收款人或供应商银行账户发起资金汇款与跨行转账"
          },
          examples: {
            ja: [
              "取引先の口座へ今月の業務委託費50万円を振り込んで",
              "田中さんの銀行口座に家賃の8万円を送金してください",
              "貯蓄用口座へ10万円を振替送金して"
            ],
            en: [
              "Wire 5,000 dollars to the supplier's bank account",
              "Send 250 dollars to Bob's checking account for rent",
              "Transfer funds to our vendor bank account today"
            ],
            zh: [
              "向供应商对公银行账户汇款转账五万元货款",
              "给李经理的银行卡转账两千五百元项目预付款",
              "发起一笔跨行资金转账汇款到合作方账户"
            ]
          }
        },
        {
          key: "request_money",
          flags: 3, // kSameTypeArgs | kRequiresArgs
          converseOf: 1, // mutual converse with send_money (index 1)!
          label: { ja: "送金リクエスト・割り勘請求の送信", en: "Request Payment / Split Bill", zh: "发起收款请求与账单分摊催收" },
          desc: {
            ja: "相手からお金を受け取るための送金リクエスト・割り勘精算リンクを送信する",
            en: "Send a payment collection request or split-bill invoice link to receive money from someone",
            zh: "向联系人或客户发送收款请求链接与聚餐差旅账单分摊催收通知"
          },
          examples: {
            ja: [
              "佐藤さんに昨日の会食の割り勘分12,000円を支払ってもらうよう請求リクエストを送って",
              "メンバーから立替交通費を回収したいので集金リクエストを作成して",
              "クライアントへ未払い分の支払いリクエストリンクを送信して"
            ],
            en: [
              "Send a payment collection request to Alex for $120 from last night's team dinner",
              "Request $80 reimbursement from Sarah using a split-bill payment link",
              "Collect overdue invoice payment from the client via payment request"
            ],
            zh: [
              "向张经理发送一笔1200元的昨晚聚餐AA分摊收款请求",
              "给同组同事发一个垫付车费的收款请求链接让他们付给我",
              "向客户发送账单催收与在线收款请求通知"
            ]
          }
        },
        {
          key: "freeze_card",
          flags: 2,
          converseOf: -1,
          label: { ja: "紛失・不正利用時のカード緊急停止", en: "Emergency Freeze Compromised Card", zh: "信用卡盗刷/遗失紧急冻结挂失" },
          desc: {
            ja: "紛失・盗難・身に覚えのない不正決済があったクレジットカードを即座に緊急停止・ロックする",
            en: "Immediately freeze and lock a lost, stolen, or fraudulently charged credit or debit card",
            zh: "立即紧急冻结并挂失遗失、被盗或发生异常境外盗刷交易的银行卡与信用卡"
          },
          examples: {
            ja: [
              "海外で身に覚えのない決済通知が来たので今すぐクレジットカードを緊急停止して",
              "財布を落としてカードを紛失したので不正利用されないようロックして",
              "不審な引き落としがあるため法人カードの利用を即時ストップしたい"
            ],
            en: [
              "I just got an unauthorized overseas charge alert — freeze my credit card immediately!",
              "Lost my wallet at the station, lock my debit and credit cards right away",
              "Stop all transactions on my corporate card due to suspicious fraud activity"
            ],
            zh: [
              "刚收到一笔境外陌生盗刷扣款提醒，赶紧帮我紧急冻结挂失信用卡！",
              "我的钱包在地铁站丢了，马上锁定冻结名下银行卡防止被盗刷",
              "发现账户有可疑异常消费，立即暂停并冻结企业信用卡交易"
            ]
          }
        },
        {
          key: "fx_rate_quote",
          flags: 0,
          converseOf: -1,
          label: { ja: "リアルタイム外貨為替レート照会（即時）", en: "Live FX Spot Exchange Rates", zh: "实时外汇牌价汇率查询（直连）" },
          desc: {
            ja: "米ドル・日本円・人民元・ユーロの現在のリアルタイム外国為替スポットレートを照会する",
            en: "Check live foreign exchange spot rates across USD, JPY, CNY, and EUR",
            zh: "实时查询美元、日元、人民币与欧元的外汇现汇买卖牌价汇率"
          },
          examples: {
            ja: [
              "今の米ドル円とユーロ円のリアルタイム為替レートを教えて",
              "外貨送金前に現在のドル円・人民元レートを確認したい",
              "今日の外国為替スポットレート一覧を見せて"
            ],
            en: [
              "What is the live USD to JPY and EUR spot exchange rate right now?",
              "Show today's foreign exchange rates for USD, JPY, and CNY",
              "Check current FX conversion rate before wiring overseas"
            ],
            zh: [
              "查一下现在美元兑人民币和日元的实时外汇牌价汇率",
              "跨境付款前先看看今天欧元和美元的实时现汇汇率",
              "显示当前主要外币实时汇率报价表"
            ]
          }
        },
        {
          key: "raise_limit",
          flags: 2,
          converseOf: -1,
          label: { ja: "カード決済・ATM引出限度額の一時引上げ", en: "Raise Daily Card / ATM Spending Limit", zh: "临时上调单日消费与ATM取现限额" },
          desc: {
            ja: "海外出張や高額決済向けに1日あたりのカード利用限度額・ATM引出上限を一時的に引き上げる",
            en: "Temporarily increase daily card spending cap or overseas ATM cash withdrawal limit",
            zh: "因商务出差或大额采购需求申请临时上调信用卡单日消费额度或境外取现上限"
          },
          examples: {
            ja: [
              "来週の海外出張に向けて法人カードの1日あたり決済限度額を一時的に引き上げたい",
              "ATMの1日引出上限額を今日だけ50万円に変更申請して",
              "高額な機材購入のためクレジットカード利用枠の上限を一時アップしたい"
            ],
            en: [
              "Temporarily raise my corporate card daily spending limit for next week's overseas trip",
              "Increase my daily ATM withdrawal cap to $2,000 for today",
              "Request a temporary credit limit boost for an equipment purchase"
            ],
            zh: [
              "下周要去海外出差，帮我申请临时上调企业信用卡单日境外消费限额",
              "今天需要大额设备采购付款，申请临时提高银行卡单日支付上限",
              "调高我的储蓄卡单日ATM取现额度上限"
            ]
          }
        }
      ],
      presets: {
        ja: [
          { tag: "⚡ 即時応答 DIRECT", text: "現在の普通預金口座の残高とカード利用可能枠を見せて", expectAction: "DIRECT", expectTop: "check_balance" },
          { tag: "🚫 否定指示ガード", text: "取引先に送金しないで、まずは現在の普通預金口座の残高だけ確認して", expectAction: "SHORTLIST", expectFlag: 64 },
          { tag: "🔁 送金⇔請求ペア保護", text: "佐藤さんに昨日の会食の割り勘分12,000円を支払ってもらうよう請求リクエストを送って", expectAction: "SHORTLIST", expectTop: "request_money" },
          { tag: "🚨 不正利用・緊急停止", text: "海外で身に覚えのない決済通知が来たので今すぐクレジットカードを緊急停止して！", expectAction: "SHORTLIST", expectTop: "freeze_card" },
          { tag: "🛡️ 業務外の雑談ブロック", text: "週末に京都で紅葉と抹茶パフェが一番おすすめのお寺はどこ？", expectAction: "ABSTAIN" }
        ],
        en: [
          { tag: "⚡ Zero-LLM DIRECT", text: "Show my current checking account and card available balance", expectAction: "DIRECT", expectTop: "check_balance" },
          { tag: "🚫 Negation Guardrail", text: "Don't wire money to the supplier yet, just check my current checking account balance", expectAction: "SHORTLIST", expectFlag: 64 },
          { tag: "🔁 Send ↔ Request Guard", text: "Send a payment collection request to Alex for $120 from last night's team dinner", expectAction: "SHORTLIST", expectTop: "request_money" },
          { tag: "🚨 Fraud Card Freeze", text: "I just got an unauthorized overseas charge alert — freeze my credit card immediately!", expectAction: "SHORTLIST", expectTop: "freeze_card" },
          { tag: "🛡️ Off-Topic Blocked", text: "What is the ideal hydration percentage for baking Neapolitan sourdough pizza at home?", expectAction: "ABSTAIN" }
        ],
        zh: [
          { tag: "⚡ 免LLM直连 DIRECT", text: "查看我当前的银行账户和信用卡可用余额", expectAction: "DIRECT", expectTop: "check_balance" },
          { tag: "🚫 否定指令护栏", text: "不要向供应商发起银行转账汇款，先查看我当前的银行账户可用余额", expectAction: "SHORTLIST", expectFlag: 64 },
          { tag: "🔁 转账⇔收款双向保护", text: "向张经理发送一笔1200元的昨晚聚餐AA分摊收款请求", expectAction: "SHORTLIST", expectTop: "request_money" },
          { tag: "🚨 盗刷紧急冻结", text: "刚收到一笔境外陌生盗刷扣款提醒，赶紧帮我紧急冻结挂失信用卡！", expectAction: "SHORTLIST", expectTop: "freeze_card" },
          { tag: "🛡️ 无关闲聊拦截", text: "周末去京都看红叶哪家寺庙风景最好、抹茶甜点最好吃？", expectAction: "ABSTAIN" }
        ]
      }
    },

    {
      id: "sre_it",
      icon: "🛠️",
      defaultShadow: true,
      defaultGate: 2,
      badge: { ja: "社内IT・SRE・MCP厳選", en: "IT Helpdesk & SRE MCP", zh: "企业IT与SRE故障分诊" },
      title: {
        ja: "社内ITヘルプデスク・SRE障害コード識別＆MCPツール絞り込み",
        en: "Enterprise IT & SRE Incident Triage (Unseen Error Codes & MCP Pruning)",
        zh: "企业IT运维与SRE故障分诊（未知故障码识别与MCP工具精选）"
      },
      summary: {
        ja: "多数の社内運用MCPツールから必要な1〜2個だけを数マイクロ秒で厳選。事前辞書にない社内固有エラーコード（E_7049 vs E_7042）も Lexical Shadow で再学習なしに100%振り分けます（ON/OFFボタンで比較可能）。",
        en: "Prunes an enterprise MCP catalog down to 1–2 tools in microseconds, while Lexical Shadow resolves unseen internal fault codes (E_7049 vs E_7042 — try toggling Lexical Shadow OFF/ON!) with zero model rebuilds.",
        zh: "在微秒内将繁杂的企业运维MCP工具集精简至1~2项，并通过 Lexical Shadow 零重训100%区分词表未见过的内部故障码（E_7049 与 E_7042，可开关对比！）。"
      },
      sampleTeach: {
        toolKey: "rotate_api_key",
        text: {
          ja: "公開GitHubリポジトリに誤ってステージング用の秘密トークンをpushしてしまった",
          en: "Accidentally pushed a staging secret token to a public GitHub repo",
          zh: "刚才不小心把预发环境的密钥Token推送到公开GitHub仓库了"
        }
      },
      tools: [
        {
          key: "check_system_status",
          flags: 0,
          converseOf: -1,
          label: { ja: "全社システム稼働ステータス確認（即時）", en: "Check Internal Platform Health", zh: "查看全公司核心系统运行状态" },
          desc: {
            ja: "全社クラウド基盤・認証基盤・基幹APIのリアルタイム稼働状況と障害有無を即時確認する",
            en: "Check real-time operational health and incident status across internal cloud platforms and core APIs",
            zh: "实时查看全公司核心云平台、认证网关与业务API的运行健康状态面板"
          },
          examples: {
            ja: [
              "現在の全社システムの稼働ステータスと障害有無を確認して",
              "社内クラウド基盤と基幹APIが正常に動いているかステータスを見せて",
              "今なにか全社的なシステム障害が起きているか稼働状況をチェックして"
            ],
            en: [
              "Check current internal platform health and system status",
              "Are all internal cloud services and core APIs operational right now?",
              "Show the live enterprise system health status dashboard"
            ],
            zh: [
              "查看一下目前全公司核心系统的实时运行健康状态",
              "现在内部云平台和核心API服务运行正常吗？看一下状态面板",
              "检查一下当前全网核心系统有没有正在发生的平台级故障"
            ]
          }
        },
        {
          key: "unlock_sso_mfa",
          flags: 2,
          converseOf: -1,
          label: { ja: "社員SSO・二要素認証（Okta MFA）解除", en: "Reset Employee SSO / Okta MFA", zh: "重置员工SSO双因素认证(MFA)" },
          desc: {
            ja: "機種変更やロックアウト時の社員SSO（Okta / Entra ID）二要素認証リセットとアカウント解除を行う",
            en: "Reset employee SSO two-factor authentication (Okta / Entra MFA) after phone replacement or account lockout",
            zh: "员工更换手机或多次输错被锁定时，重置企业SSO单点登录双因素认证(Okta MFA)并解锁账号"
          },
          examples: {
            ja: [
              "スマホを機種変更してOktaの二要素認証に入れなくなったのでMFAをリセットして",
              "SSOログインに連続失敗してアカウントがロックされたので解除をお願いします",
              "社員アカウントの二段階認証デバイスを再登録したい"
            ],
            en: [
              "Got a new phone and cannot pass Okta two-factor authentication — please reset my MFA",
              "My employee SSO account got locked out after failed login attempts, unlock it",
              "Re-enroll my corporate 2FA authenticator device for SSO login"
            ],
            zh: [
              "换了新手机没法通过Okta双因素认证登录，请帮我重置一下MFA绑定",
              "企业SSO单点登录输错密码账号被锁了，麻烦帮我解除锁定",
              "重新绑定一下我员工账号的二步验证动态口令设备"
            ]
          }
        },
        {
          key: "diag_e7042",
          flags: 2,
          converseOf: -1,
          label: { ja: "本番クラスタ障害ランブック：E_7042", en: "Cluster Fault Runbook: E_7042", zh: "生产集群故障预案：E_7042" },
          desc: {
            ja: "本番ワーカークラスタで発火した内部障害コード E_7042 の診断ログ収集とノード復旧ランブックを実行する",
            en: "Collect diagnostic trace logs and run automated node recovery runbook for internal fault code E_7042",
            zh: "采集生产集群内部告警故障码 E_7042 的诊断追踪日志并执行节点自动恢复预案"
          },
          examples: {
            ja: [
              "本番ノードで内部エラー E_7042 が多発しています。診断ランブックを実行して",
              "障害コード E_7042 のトレースログ回収と自動復旧ジョブを走らせて",
              "ワーカークラスタで E_7042 アラートが鳴ったので原因を調査して"
            ],
            en: [
              "Production worker is throwing fault E_7042 repeatedly — execute the diagnostic runbook",
              "Collect trace logs and trigger automated node recovery for error E_7042",
              "Pager alerted on internal fault E_7042 in production cluster"
            ],
            zh: [
              "生产工作节点持续抛出内部故障码 E_7042，马上执行诊断恢复预案",
              "采集告警码 E_7042 的追踪日志并启动节点自动恢复任务",
              "线上集群刚才触发了 E_7042 故障告警，立刻排查"
            ]
          }
        },
        {
          key: "diag_e7049",
          flags: 2,
          converseOf: -1,
          label: { ja: "本番クラスタ障害ランブック：E_7049", en: "Cluster Fault Runbook: E_7049", zh: "生产集群故障预案：E_7049" },
          desc: {
            ja: "本番ワーカークラスタで発火した内部障害コード E_7049 の診断ログ収集とノード復旧ランブックを実行する",
            en: "Collect diagnostic trace logs and run automated node recovery runbook for internal fault code E_7049",
            zh: "采集生产集群内部告警故障码 E_7049 的诊断追踪日志并执行节点自动恢复预案"
          },
          examples: {
            ja: [
              "本番ノードで内部エラー E_7049 が多発しています。診断ランブックを実行して",
              "障害コード E_7049 のトレースログ回収と自動復旧ジョブを走らせて",
              "ワーカークラスタで E_7049 アラートが鳴ったので原因を調査して"
            ],
            en: [
              "Production worker is throwing fault E_7049 repeatedly — execute the diagnostic runbook",
              "Collect trace logs and trigger automated node recovery for error E_7049",
              "Pager alerted on internal fault E_7049 in production cluster"
            ],
            zh: [
              "生产工作节点持续抛出内部故障码 E_7049，马上执行诊断恢复预案",
              "采集告警码 E_7049 的追踪日志并启动节点自动恢复任务",
              "线上集群刚才触发了 E_7049 故障告警，立刻排查"
            ]
          }
        },
        {
          key: "rollback_deploy",
          flags: 2,
          converseOf: -1,
          label: { ja: "本番リリース緊急ロールバック", en: "Rollback Service Deployment", zh: "生产服务发布紧急回滚" },
          desc: {
            ja: "デプロイ直後にエラー率が急増したマイクロサービスを直前の安定バージョンへ緊急ロールバックする",
            en: "Immediately roll back a broken microservice release to the last known healthy container image",
            zh: "新版本上线后错误率飙升时，将微服务部署紧急回滚至上一稳定镜像版本"
          },
          examples: {
            ja: [
              "さっきデプロイした決済APIの500エラーが急増しているので直前の安定版へロールバックして",
              "本番リリースv2.4.8を切り戻して前のバージョンに戻してください",
              "カナリアリリースで異常が出たのでデプロイを即時ロールバックしたい"
            ],
            en: [
              "500 errors spiked right after pushing v2.4.8 — roll back the checkout deployment immediately",
              "Revert the production microservice release back to the previous stable image",
              "Abort canary rollout and roll back staging and prod deployments"
            ],
            zh: [
              "刚发布的支付服务500错误率飙升，立即把生产部署紧急回滚到上一稳定版本",
              "灰度发布出现严重异常，马上终止发布并回滚线上镜像",
              "把刚才上线的v2.4.8版本切回上一个正常版本"
            ]
          }
        },
        {
          key: "rotate_api_key",
          flags: 2,
          converseOf: -1,
          label: { ja: "APIキー・シークレット失効＆ローテーション", en: "Revoke & Rotate Service API Key", zh: "吊销并轮换服务账号API密钥" },
          desc: {
            ja: "漏洩疑いや有効期限切れのサービスアカウントAPIキー・シークレットを即時失効し再発行する",
            en: "Revoke a leaked or expiring service-account API key and issue a rotated secret to Vault",
            zh: "紧急吊销疑似泄露或即将过期的服务账号API密钥，并在密钥库中签发轮换新凭证"
          },
          examples: {
            ja: [
              "外部委託先が使っていた古いAPIキーを失効させて新しいシークレットにローテーションして",
              "サービスアカウントの認証キー有効期限が明日切れるので更新・再発行したい",
              "ログにAPIキーが露出していたので即座に無効化して作り直して"
            ],
            en: [
              "Revoke the contractor's old service API key and rotate a fresh secret into Vault",
              "Our production webhook API token expires tomorrow — rotate and reissue it",
              "An API credential appeared in CI logs, invalidate and rotate it right now"
            ],
            zh: [
              "立即吊销外包团队旧的服务API密钥，并轮换签发新的密钥写入Vault",
              "生产回调接口的API凭证快过期了，帮我完成密钥轮换更新",
              "CI构建日志里意外打印出了密钥，马上作废该API Key并重新生成"
            ]
          }
        },
        {
          key: "grant_vpn_role",
          flags: 2,
          converseOf: -1,
          label: { ja: "VPN・ステージングDB一時権限の申請", en: "Request Temporary VPN / DB Access", zh: "申请临时零信任VPN与预发库权限" },
          desc: {
            ja: "障害調査や検証作業向けにゼロトラストVPNおよびステージングDB読み取り権限を時間限定で付与する",
            en: "Grant time-boxed zero-trust VPN and read-only staging database IAM permissions",
            zh: "为排查问题或联调测试申请限时零信任VPN通道与预发数据库只读访问权限"
          },
          examples: {
            ja: [
              "不具合再現テストのためステージングDBの読み取り権限と開発VPNアクセスを4時間付与して",
              "外部拠点から検証環境へ接続したいのでゼロトラストVPN権限を申請します",
              "監査ログ確認用にステージング環境のReadOnlyロールを一時開放して"
            ],
            en: [
              "Grant me 4-hour read-only staging DB access and zero-trust VPN role for bug reproduction",
              "Request temporary developer VPN tunnel permissions for remote debugging",
              "Enable time-boxed read access to the staging analytics cluster"
            ],
            zh: [
              "为了复现线上缺陷，申请开通4小时预发数据库只读权限与零信任VPN访问",
              "远程联调需要连接测试内网，帮我开通临时研发VPN权限",
              "申请临时授权预发环境数据查询只读角色"
            ]
          }
        }
      ],
      presets: {
        ja: [
          { tag: "🏷️ 未知エラー E_7049", text: "本番ノードで内部エラー E_7049 が多発しています。診断ランブックを実行して", expectAction: "SHORTLIST", expectTop: "diag_e7049", shadowDemo: true },
          { tag: "🏷️ 未知エラー E_7042", text: "ワーカークラスタで E_7042 アラートが鳴ったのでトレース回収を走らせて", expectAction: "SHORTLIST", expectTop: "diag_e7042", shadowDemo: true },
          { tag: "🔄 障害対応中の言い直し", text: "ステージングDBの読み取り権限を付与して——あ、やっぱり先にOktaの二要素認証ロックを解除して", expectAction: "SHORTLIST", expectTop: "unlock_sso_mfa" },
          { tag: "⚡ 即時応答 DIRECT", text: "現在の全社システムの稼働ステータスと障害有無を確認して", expectAction: "DIRECT", expectTop: "check_system_status" },
          { tag: "🛡️ 業務外の雑談ブロック", text: "来月の社員旅行の温泉旅館の夕食バイキングってカニ食べ放題ある？", expectAction: "ABSTAIN" }
        ],
        en: [
          { tag: "🏷️ Unseen Fault E_7049", text: "Production worker is throwing fault E_7049 repeatedly — execute the diagnostic runbook", expectAction: "SHORTLIST", expectTop: "diag_e7049", shadowDemo: true },
          { tag: "🏷️ Unseen Fault E_7042", text: "Pager alerted on internal fault E_7042 in production cluster — collect trace logs", expectAction: "SHORTLIST", expectTop: "diag_e7042", shadowDemo: true },
          { tag: "🔄 On-Call Correction", text: "Grant me read-only staging DB access — wait no, actually reset my locked Okta MFA first", expectAction: "SHORTLIST", expectTop: "unlock_sso_mfa" },
          { tag: "⚡ Zero-LLM DIRECT", text: "Check current internal platform health and system status", expectAction: "DIRECT", expectTop: "check_system_status" },
          { tag: "🛡️ Off-Topic Blocked", text: "Does the resort hotel for next month's company retreat have an all-you-can-eat crab buffet?", expectAction: "ABSTAIN" }
        ],
        zh: [
          { tag: "🏷️ 未知故障码 E_7049", text: "生产工作节点持续抛出内部故障码 E_7049，马上执行诊断恢复预案", expectAction: "SHORTLIST", expectTop: "diag_e7049", shadowDemo: true },
          { tag: "🏷️ 未知故障码 E_7042", text: "线上集群刚才触发了 E_7042 故障告警，采集追踪日志排查", expectAction: "SHORTLIST", expectTop: "diag_e7042", shadowDemo: true },
          { tag: "🔄 值班中途改口", text: "帮我申请预发数据库只读权限——不对，等一下先帮我重置企业SSO双因素认证解锁账号", expectAction: "SHORTLIST", expectTop: "unlock_sso_mfa" },
          { tag: "⚡ 免LLM直连 DIRECT", text: "查看一下目前全公司核心系统的实时运行健康状态", expectAction: "DIRECT", expectTop: "check_system_status" },
          { tag: "🛡️ 无关闲聊拦截", text: "下个月公司团建去的温泉度假酒店自助晚餐有不限量螃蟹吗？", expectAction: "ABSTAIN" }
        ]
      }
    },

    {
      id: "clinic",
      icon: "🏥",
      defaultShadow: true,
      defaultGate: 2,
      badge: { ja: "医療受付・即時学習＆忘却", en: "Clinic Desk & Privacy Erasure", zh: "医疗门诊与隐私即时擦除" },
      title: {
        ja: "医療クリニック受付・処方箋案内＆現場1-Shot学習／即時忘却",
        en: "Healthcare Clinic Reception — Live 1-Shot Adaptation & Certified Erasure",
        zh: "医疗门诊预约导诊・现场1-Shot学习与隐私记录即时擦除"
      },
      summary: {
        ja: "診療時間案内（DIRECT）、診察予約変更、定期処方リフィルに加え、右パネルから新設の「車内ドライブスルー発熱検査」などの現場表現を1文で即学習し、誤登録データを1クリックで完全消去（Unlearn）する運用を体験できます。",
        en: "Handles clinic hours (DIRECT), appointment rescheduling, and prescription refills — plus lets reception staff teach a brand-new 'curbside car fever swab' workflow in < 1 ms and erase sensitive records on demand.",
        zh: "支持接诊时间直连答复（DIRECT）、门诊改期与慢病续方；右侧面板可体验一线导诊台1句话亚毫秒级新增“停车场免下车发热采样”指引，并一键无痕擦除含患者隐私的误录语料。"
      },
      sampleTeach: {
        toolKey: "vaccine_desk",
        text: {
          ja: "38.5度の発熱があるので駐車場の車に乗ったままドライブスルー検査を受けたい",
          en: "I have a 101F fever and want a curbside drive-through swab from my car",
          zh: "我发烧38.5度，想在门诊停车场车里做免下车呼吸道采样检测"
        }
      },
      tools: [
        {
          key: "clinic_hours",
          flags: 0,
          converseOf: -1,
          label: { ja: "本日の診療受付時間・駐車場案内（即時）", en: "Clinic Opening Hours & Parking", zh: "今日门诊接诊时间与停车指引" },
          desc: {
            ja: "本日の外来受付時間、休診曜日、および提携駐車場・アクセス案内を即時回答する",
            en: "Check today's outpatient reception hours, holiday schedule, and clinic parking directions",
            zh: "实时查询门诊今日接诊时间段、周末停诊安排与院区停车场导航指引"
          },
          examples: {
            ja: [
              "今日の午後の診療受付時間と何時まで開いているか教えて",
              "土曜日の外来診療時間と提携駐車場の場所を確認したい",
              "本日のクリニックの受付終了時刻と休診日を教えてください"
            ],
            en: [
              "What are today's afternoon clinic reception hours and closing time?",
              "Check Saturday outpatient opening hours and clinic parking info",
              "Is the clinic open this evening and where can patients park?"
            ],
            zh: [
              "请问今天下午门诊几点开始接诊、最晚几点停止挂号？",
              "查一下周六门诊的营业时间和医院配套停车场位置",
              "看一下今天门诊部的上下班时间与停诊日安排"
            ]
          }
        },
        {
          key: "book_reschedule",
          flags: 2,
          converseOf: -1,
          label: { ja: "外来診察予約の取得・日時変更", en: "Book or Reschedule Appointment", zh: "门诊预约挂号与就诊改期" },
          desc: {
            ja: "内科・専門外来の診察予約の新規取得、予約日時の変更、またはキャンセルを行う",
            en: "Schedule a new doctor visit, move an existing outpatient appointment to another day, or cancel",
            zh: "办理内科及专科门诊挂号预约、调整已约就诊日期时间段或取消预约"
          },
          examples: {
            ja: [
              "来週火曜日の午前中に予約していた内科の診察を木曜日の午後へ変更したい",
              "初診で消化器内科の先生の外来診察予約を取りたいです",
              "明日の10時の通院予約を急用が入ったためキャンセル・日程変更お願いします"
            ],
            en: [
              "Move my Tuesday morning internal medicine appointment to Thursday afternoon",
              "Book a new outpatient consultation with Dr. Patel next week",
              "I need to reschedule tomorrow's 10 AM clinic checkup slot"
            ],
            zh: [
              "我想把下周二上午预约的内科门诊改期到周四下午",
              "帮我预约一个下周消化内科专家的初诊门诊号",
              "明天上午十点的复诊临时有事去不了，帮我改约到周五"
            ]
          }
        },
        {
          key: "prescription_refill",
          flags: 2,
          converseOf: -1,
          label: { ja: "定期処方薬・慢性疾患リフィル申請", en: "Routine Prescription Refill", zh: "慢性病常用药与过敏药处方续开" },
          desc: {
            ja: "血圧・コレステロール・花粉症などの継続服用薬の処方箋リフィル発行と薬局送信を依頼する",
            en: "Request a refill prescription for ongoing blood pressure, allergy, or chronic medication sent to pharmacy",
            zh: "申请高血压、降脂或过敏鼻炎等长期常用药物的电子处方续开并流转至药房取药"
          },
          examples: {
            ja: [
              "毎月飲んでいる血圧とコレステロールのお薬が残り3日分なので処方箋リフィルをお願い",
              "いつもの花粉症の点鼻薬と飲み薬を近所の調剤薬局へ処方送信してほしい",
              "定期処方薬の継続リフィル発行を申請したいです"
            ],
            en: [
              "My daily blood pressure medication runs out in three days — request a pharmacy prescription refill",
              "Send a refill of my seasonal allergy nasal spray prescription to my local pharmacy",
              "Renew my routine monthly chronic medication prescription"
            ],
            zh: [
              "我平时一直吃的降压药只剩三天量了，麻烦帮我续开电子处方发到药房",
              "申请续开常用的过敏性鼻炎喷雾和口服药处方",
              "慢性病长期规律服用的药物快吃完了，需要办理处方续方"
            ]
          }
        },
        {
          key: "vaccine_desk",
          flags: 2,
          converseOf: -1,
          label: { ja: "予防接種・季節性ワクチン＆感染症検査窓口", en: "Flu Shot, Vaccines & Infection Swab", zh: "流感疫苗预防接种与感染采样专窗" },
          desc: {
            ja: "季節性インフルエンザ予防接種、海外渡航ワクチン、および発熱・感染症検査枠を案内・予約する",
            en: "Book seasonal influenza vaccination, travel immunization shots, or dedicated respiratory infection testing",
            zh: "预约季节性流感疫苗接种、出境旅行免疫接种及呼吸道感染专项采样检测"
          },
          examples: {
            ja: [
              "家族3人分の季節性インフルエンザ予防接種ワクチンを今週末に予約したい",
              "海外赴任前に必要なA型肝炎と破傷風の渡航ワクチン接種を受けたい",
              "今シーズンのインフルエンザワクチン接種の空き枠を取ってください"
            ],
            en: [
              "Schedule seasonal flu shot vaccinations for three family members this weekend",
              "Book travel immunization vaccines for Hepatitis A and tetanus before my trip",
              "Reserve an appointment slot at the influenza vaccination desk"
            ],
            zh: [
              "想帮家里三口人预约本周末的季节性流感疫苗预防接种",
              "出国公派前需要打甲肝和破伤风旅行疫苗，帮我预约接种专窗",
              "预约一个今年冬季流感疫苗接种的门诊号"
            ]
          }
        },
        {
          key: "medical_cert",
          flags: 2,
          converseOf: -1,
          label: { ja: "会社提出用・傷病手当の診断書発行", en: "Doctor's Note & Medical Certificate", zh: "开具病假证明与医疗诊断证明书" },
          desc: {
            ja: "職場への休職提出用や保険請求用の医師診断書・通院証明書の発行を申し込む",
            en: "Request an official signed doctor's note, sick-leave certificate, or insurance medical form",
            zh: "申请开具单位请假所需的正式病假条、医疗诊断证明书或保险理赔就诊证明"
          },
          examples: {
            ja: [
              "会社の人事部へ休職届を出すために医師の診断書を発行してほしい",
              "医療保険の給付金請求に使う通院証明書・診断書をお願いしたいです",
              "先週入院・通院した分の就労復帰用の診断書を作成してください"
            ],
            en: [
              "I need an official signed doctor's note and medical certificate for my employer HR leave",
              "Request a completed medical certificate form for my health insurance claim",
              "Issue a return-to-work medical clearance certificate from my visit"
            ],
            zh: [
              "单位人事部门请病假需要提交正式的医生诊断证明书，麻烦帮我开具",
              "商业医疗险理赔需要一份盖章的门诊就诊证明与诊断书",
              "申请开具上周看病休息的病假证明单"
            ]
          }
        }
      ],
      presets: {
        ja: [
          { tag: "⚡ 即時応答 DIRECT", text: "今日の午後の診療受付時間と何時まで開いているか教えて", expectAction: "DIRECT", expectTop: "clinic_hours" },
          { tag: "🔄 患者さんの言い直し", text: "会社提出用の診断書をお願いしたい——あ、やっぱり先に火曜日の診察予約を木曜日の午後へ変更して", expectAction: "SHORTLIST", expectTop: "book_reschedule" },
          { tag: "💊 定期処方リフィル", text: "毎月飲んでいる血圧のお薬が残り3日分なので近所の薬局へ処方箋リフィルをお願い", expectAction: "SHORTLIST", expectTop: "prescription_refill" },
          { tag: "🔗 予約変更＋診断書の複合", text: "来週火曜日の内科の診察予約を木曜日に変更して、それから会社提出用の医師の診断書も発行してほしい", expectClauses: ["book_reschedule", "medical_cert"] },
          { tag: "🛡️ 業務外の雑談ブロック", text: "最近発売された新型ミラーレス一眼カメラの夜景撮影性能ってどう？", expectAction: "ABSTAIN" }
        ],
        en: [
          { tag: "⚡ Zero-LLM DIRECT", text: "What are today's afternoon clinic reception hours and closing time?", expectAction: "DIRECT", expectTop: "clinic_hours" },
          { tag: "🔄 Patient Self-Correction", text: "I need a medical certificate for HR — wait no, actually reschedule my Tuesday morning appointment to Thursday first", expectAction: "SHORTLIST", expectTop: "book_reschedule" },
          { tag: "💊 Prescription Refill", text: "My daily blood pressure medication runs out in three days — request a pharmacy prescription refill", expectAction: "SHORTLIST", expectTop: "prescription_refill" },
          { tag: "🔗 Reschedule + Doctor's Note", text: "Move my Tuesday internal medicine appointment to Thursday and then issue a signed doctor's note for HR", expectClauses: ["book_reschedule", "medical_cert"] },
          { tag: "🛡️ Off-Topic Blocked", text: "How good is the low-light autofocus on the new full-frame mirrorless camera?", expectAction: "ABSTAIN" }
        ],
        zh: [
          { tag: "⚡ 免LLM直连 DIRECT", text: "请问今天下午门诊几点开始接诊、最晚几点停止挂号？", expectAction: "DIRECT", expectTop: "clinic_hours" },
          { tag: "🔄 患者中途改口", text: "我想开一份请假诊断证明书——不对，算了还是先把下周二上午的内科预约改期到周四下午吧", expectAction: "SHORTLIST", expectTop: "book_reschedule" },
          { tag: "💊 慢病处方续开", text: "我平时一直吃的降压药只剩三天量了，麻烦帮我续开电子处方发到药房", expectAction: "SHORTLIST", expectTop: "prescription_refill" },
          { tag: "🔗 改期＋开证明双诉求", text: "先把下周二上午的内科门诊改期到周四下午，然后帮我开具单位请假用的医生诊断证明书", expectClauses: ["book_reschedule", "medical_cert"] },
          { tag: "🛡️ 无关闲聊拦截", text: "最近刚发布的那款全画幅微单相机夜景对焦性能怎么样？", expectAction: "ABSTAIN" }
        ]
      }
    },

    {
      id: "smart_office",
      icon: "🎙️",
      defaultShadow: true,
      defaultGate: 2,
      badge: { ja: "店舗・オフィス音声操作", en: "Store & Office Voice ASR", zh: "门店与智能办公语音" },
      title: {
        ja: "店舗・スマートオフィス音声受付（句読点なしASR言い直し＆複合指示）",
        en: "Smart Office & Retail Voice Tablet (Space-Free ASR Corrections & Multi-Action)",
        zh: "智能办公与门店语音终端（无标点语音改口・礼貌尾词免疫）"
      },
      summary: {
        ja: "音声認識（ASR）特有の句読点・スペースがない一続きの発話でも、途中の言い直し（「エアコンを24度にしてやっぱりプロジェクターのHDMI画面共有に切り替えてありがとうございます」）と末尾の挨拶を正確に分離します。",
        en: "Handles raw streaming voice transcripts with no punctuation — absorbing mid-utterance corrections and polite trailing sign-offs ('thank you') without decaying the intended command.",
        zh: "针对语音识别（ASR）无标点连读转写，精准衰减中途改口前的作废指令，并对句尾礼貌用语（“谢谢”）保持完全免疫。"
      },
      sampleTeach: {
        toolKey: "pos_receipt_roll",
        text: {
          ja: "セルフレジ3番でお札詰まりエラーが出たのでスタッフ応援お願い",
          en: "Self-checkout lane 3 has a jammed banknote acceptor — send floor assistance",
          zh: "三号自助收银机纸币识别器卡钞报错了，麻烦派店员过来处理一下"
        }
      },
      tools: [
        {
          key: "wifi_guest_qr",
          flags: 0,
          converseOf: -1,
          label: { ja: "来客用ゲストWi-Fi・QRコード表示（即時）", en: "Show Visitor Guest Wi-Fi QR", zh: "显示访客Wi-Fi密码与二维码" },
          desc: {
            ja: "受付タブレットに来客用ゲストWi-FiのSSID・パスワードおよび接続用QRコードを即時表示する",
            en: "Instantly display visitor guest Wi-Fi SSID, password, and scan-to-connect QR code on screen",
            zh: "在前台平板上立即显示访客专用Wi-Fi名称、密码与扫码连网二维码"
          },
          examples: {
            ja: [
              "来客用のゲストWi-FiのパスワードとQRコードを出して",
              "お客様がネットに繋ぎたいのでゲストWi-Fi接続QRを表示して",
              "訪問者用のフリーWi-Fiパスワードを画面に見せて"
            ],
            en: [
              "Show the visitor guest Wi-Fi password and QR code",
              "Display the guest wireless network login QR on the reception tablet",
              "What is today's guest Wi-Fi password for visitors?"
            ],
            zh: [
              "把访客专用Wi-Fi密码和连接二维码调出来",
              "客户要连无线网，在屏幕上显示一下访客Wi-Fi扫码二维码",
              "查看今天接待区访客Wi-Fi的连接密码"
            ]
          }
        },
        {
          key: "room_av_setup",
          flags: 2,
          converseOf: -1,
          label: { ja: "会議室プロジェクター・HDMI画面共有切替", en: "Switch Room Projector & HDMI AV", zh: "切换会议室投影仪HDMI投屏与音响" },
          desc: {
            ja: "会議室のプロジェクター電源、HDMI画面共有入力、およびWeb会議用スピーカーマイクを切り替える",
            en: "Switch conference room projector HDMI screen-sharing input and video-call speakerphone audio",
            zh: "切换会议室投影仪HDMI画面共享输入源、无线投屏与远程会议麦克风音响"
          },
          examples: {
            ja: [
              "会議室のプロジェクターをHDMI画面共有モードに切り替えて",
              "モニターにPCの画面が映らないのでプロジェクター入力とスピーカー設定を直して",
              "Web会議用に大型スクリーンへのワイヤレス画面投影とマイクをオンにして"
            ],
            en: [
              "Switch the conference room projector to HDMI screen-sharing mode",
              "Turn on the meeting room wall display and route audio to the ceiling mic",
              "Connect laptop presentation output to the room projector HDMI input"
            ],
            zh: [
              "把会议室投影仪切换到HDMI投屏画面共享模式",
              "打开大会议室大屏无线投屏并连接吸顶麦克风音响",
              "笔记本电脑连不上会议室投影仪信号源，帮我切换HDMI输入"
            ]
          }
        },
        {
          key: "hvac_climate",
          flags: 2,
          converseOf: -1,
          label: { ja: "会議室・売り場エアコン温度・換気調整", en: "Adjust Room AC Temperature & Airflow", zh: "调节会议室与门店空调温度新风" },
          desc: {
            ja: "会議室や店舗フロアのエアコン設定温度・冷暖房風量・換気モードを調整する",
            en: "Adjust conference room or store floor air-conditioning thermostat temperature and ventilation",
            zh: "调节会议室或门店营业区空调设定温度、制冷制热风量与新风换气模式"
          },
          examples: {
            ja: [
              "会議室が蒸し暑いのでエアコンの設定温度を23度に下げて涼しくして",
              "店舗フロアの冷房が少し寒すぎるので空調を2度上げてください",
              "大会議室の換気ファンとエアコン風量を強めに調整して"
            ],
            en: [
              "The meeting room feels warm — lower the air conditioning thermostat to 70 degrees",
              "Raise the store floor AC temperature by two degrees and turn on fresh-air ventilation",
              "Cool down Conference Room B before the client presentation starts"
            ],
            zh: [
              "会议室里有点闷热，把空调温度调低到二十三度并开启新风换气",
              "门店一层冷气太足有点冷，把空调设定温度调高两度",
              "客户马上到大会议室了，先把空调制冷风量开大一点降温"
            ]
          }
        },
        {
          key: "visitor_badge",
          flags: 2,
          converseOf: -1,
          label: { ja: "来訪者入館証（ゲストバッジ）発行・担当者呼出", en: "Issue Visitor Badge & Notify Host", zh: "打印前台访客通行证并通知接待人" },
          desc: {
            ja: "受付での来訪者入館証（セキュリティバッジ）の印刷発行と社内担当者への到着通知を行う",
            en: "Print a temporary visitor security access badge at reception and notify the host employee",
            zh: "在前台打印临时访客门禁通行证，并向内部接待员工发送访客到达通知"
          },
          examples: {
            ja: [
              "14時のお約束で来社されたお客様2名分の入館証を発行して担当者を呼び出して",
              "受付に来訪者が到着したのでゲスト入館バッジを印刷してください",
              "取引先さま用の1日セキュリティ入館証を発行してSlackで担当へ通知して"
            ],
            en: [
              "Print two temporary visitor security badges at reception and notify their host",
              "Our 2 PM client guests arrived in the lobby — issue visitor passes",
              "Check in a vendor guest and print a day-pass access badge"
            ],
            zh: [
              "下午两点预约的两位客户已到前台，请打印访客通行证并通知接待同事",
              "大堂有合作方访客登记，帮我签发一张当日临时门禁访客卡",
              "打印访客入场胸牌并发消息呼叫市场部对接人出来迎接"
            ]
          }
        },
        {
          key: "pos_receipt_roll",
          flags: 2,
          converseOf: -1,
          label: { ja: "店舗レジ釣り銭補充・レシートロール紙交換", en: "POS Register Change & Receipt Paper", zh: "收银台补充零钱与更换热敏小票纸" },
          desc: {
            ja: "店舗POSレジの釣り銭（硬貨・千円札）補充および感熱レシートロール紙の交換応援を要請する",
            en: "Dispatch back-office support to replenish POS register change or thermal receipt paper rolls",
            zh: "呼叫后仓支援为门店POS收银台补充零钱硬币或更换热敏打印小票纸卷"
          },
          examples: {
            ja: [
              "2番レジのレシート感熱ロール紙が切れそうなので交換用を持ってきて",
              "1番POSレジで千円札と百円玉の釣り銭が不足しているので補充をお願い",
              "会計レジのレシートプリンター用紙交換と釣り銭両替の応援を呼んで"
            ],
            en: [
              "Register 2 is almost out of thermal receipt paper — bring a replacement roll",
              "POS lane 1 is running low on five-dollar bills and quarters, send change replenishment",
              "Need receipt printer roll swap at the front checkout counter"
            ],
            zh: [
              "二号收银台的热敏小票打印纸快用完了，麻烦送一卷新的过来更换",
              "一号POS收银机零钱和十元纸币不够找零了，请后台赶紧补一点备用金",
              "前台结账收银台需要更换小票纸卷并补充硬币零钱"
            ]
          }
        }
      ],
      presets: {
        ja: [
          { tag: "🎙️ 句読点なし音声の言い直し", text: "会議室のエアコンを23度にしてやっぱりプロジェクターをHDMI画面共有モードに切り替えてありがとうございます", expectAction: "SHORTLIST", expectTop: "room_av_setup" },
          { tag: "⚡ 即時表示 DIRECT", text: "来客用のゲストWi-FiのパスワードとQRコードを出して", expectAction: "DIRECT", expectTop: "wifi_guest_qr" },
          { tag: "🔗 入館証＋空調の複合指示", text: "受付のお客様2名分の入館証を発行して、それから会議室のエアコンを23度に下げて涼しくして", expectClauses: ["visitor_badge", "hvac_climate"] },
          { tag: "🧾 店舗レジ用紙交換", text: "2番レジのレシート感熱ロール紙が切れそうなので交換用を持ってきて", expectAction: "SHORTLIST", expectTop: "pos_receipt_roll" },
          { tag: "🛡️ 休憩雑談ブロック", text: "週末に西湖でボートに乗って蓮の花を見に行く予定なんだけど天気どうかな？", expectAction: "ABSTAIN" }
        ],
        en: [
          { tag: "🎙️ Space-Free ASR Correction", text: "Lower the meeting room air conditioning to 70 degrees wait no switch the conference room projector to HDMI screen sharing mode thank you", expectAction: "SHORTLIST", expectTop: "room_av_setup" },
          { tag: "⚡ Zero-LLM DIRECT", text: "Show the visitor guest Wi-Fi password and QR code", expectAction: "DIRECT", expectTop: "wifi_guest_qr" },
          { tag: "🔗 Badge + AC Compound", text: "Print two temporary visitor security badges at reception and then lower the meeting room air conditioning thermostat", expectClauses: ["visitor_badge", "hvac_climate"] },
          { tag: "🧾 POS Receipt Paper", text: "Register 2 is almost out of thermal receipt paper — bring a replacement roll", expectAction: "SHORTLIST", expectTop: "pos_receipt_roll" },
          { tag: "🛡️ Off-Topic Chatter", text: "Did you watch the finale of that mystery drama series on television last night?", expectAction: "ABSTAIN" }
        ],
        zh: [
          { tag: "🎙️ 无标点语音改口＋谢谢", text: "把会议室空调调低到二十三度不对等一下先把会议室投影仪切换到HDMI投屏画面共享模式谢谢", expectAction: "SHORTLIST", expectTop: "room_av_setup" },
          { tag: "⚡ 免LLM直连 DIRECT", text: "把访客专用Wi-Fi密码和连接二维码调出来", expectAction: "DIRECT", expectTop: "wifi_guest_qr" },
          { tag: "🔗 访客证＋调空调双任务", text: "先在前台打印两位客户的访客通行证，然后把会议室空调温度调低到二十三度", expectClauses: ["visitor_badge", "hvac_climate"] },
          { tag: "🧾 收银台换小票纸", text: "二号收银台的热敏小票打印纸快用完了，麻烦送一卷新的过来更换", expectAction: "SHORTLIST", expectTop: "pos_receipt_roll" },
          { tag: "🛡️ 无关闲聊拦截", text: "周末去西湖划船看荷花天气和风景怎么样？", expectAction: "ABSTAIN" }
        ]
      }
    },

    {
      id: "game_npc",
      icon: "🎮",
      defaultShadow: true,
      defaultGate: 2,
      badge: { ja: "自由入力ゲームNPC会話", en: "Free-Text Game NPC", zh: "自由输入游戏NPC对话" },
      title: {
        ja: "RPG・オープンワールドの自由入力NPC会話（18意図 × 342台詞バンク）",
        en: "Free-Text RPG NPC Dialogue & Engine Dispatch (18 Intents × 342 Voiced Lines)",
        zh: "开放世界游戏自由输入NPC对话（18大意图 × 342句角色台词库）"
      },
      summary: {
        ja: "セリフ1本を1クラスに乱立させず「18個の直交したプレイヤー意図 × 各6パターンの台詞バンク（日英中342台詞）」の2層に分離することで、分類ノイズをゼロに保ったまま「よお親父」「高えよまけて」「ゴミ売る」「酒場どこ」「ぶっ飛ばすぞ」といった雑な自由入力にも約12µs（120FPS・LLM課金ゼロ）で人間味のある反応を返します。同じ意図を連打するとNPCの呆れ・怒り台詞が段階変化し、Pythonや確定申告などの現実メタ質問はABSTAINで世界観を守ります。",
        en: "Separating 18 orthogonal player intents (in Spinarc C++17) from a 342-line contextual dialogue bank (6 variations × 3 languages, plus repeat-pestering escalation) eliminates class-splitting noise while handling sloppy gamer inputs ('yo old man', 'too pricey discount pls', 'buy my junk', 'where is the tavern', 'wanna fight?') in ~12 µs at 120 FPS — and blocks out-of-world Python/tax prompts via ABSTAIN.",
        zh: "采用「18个正交玩家意图（C++17路由层）× 342句多变台词库（每意图6句×中日英三语＋连续追问情绪递进）」双层架构：既彻底避免把几百句台词直接塞进分类器造成的概率稀释噪声，又能对“老头好啊”“太贵了便宜点”“收破烂吗”“酒馆在哪”“想打架是吧”等随意输入在约12微秒（120FPS）内给出鲜活回应，并用ABSTAIN拦截写Python算税等出戏提问。"
      },
      npcMeta: {
        speaker: {
          ja: "鍛冶師＆ギルド主 ガルド",
          en: "Blacksmith & Guildmaster Garrick",
          zh: "王都铁匠兼公会掌柜 加里克"
        },
        abstainHook: "ImmersionGuard::PlayDiegeticShrug(\"out_of_world_utterance\")",
        abstainReplies: {
          ja: [
            "「……なんだそりゃ、異国の妙な呪文か？ 鍛冶・修理・遺物鑑定かギルドの用件ならはっきり言いな！」",
            "「おいおい、頭に妙な霧でもかかってんのか？ 剣を打つか、クエストを受けるか、この世界の言葉で頼むぜ。」",
            "「はあ？ 王都で50年金床を叩いてるが、そんな謎の言葉は聞いたことがねえな。」",
            "「迷宮の瘴気を吸いすぎたんじゃねえか？ 水でも飲んで落ち着いてから用件を言いな。」",
            "「賢者の塔の暗号みてえだな……俺はしがない鍛冶屋だ、武器か冒険の話にしてくれ。」",
            "「何をブツブツ詠唱してやがる。店の中で変な禁術を発動させるんじゃねえぞ！」"
          ],
          en: [
            "“…What kind of strange foreign incantation is that, traveler? Speak plainly if you need steel or a guild contract!”",
            "“Did dungeon miasma scramble your wits? I forge blades and post bounties — I don't speak planar riddles.”",
            "“Hah? Fifty years at the royal anvil and I've never heard gibberish like that.”",
            "“Sounds like archmage cipher-talk to me. Keep it to weapons, repairs, rumors, or guild work!”",
            "“Careful muttering weird spells in my smithy — one stray spark near the coal bin and we're both toast.”",
            "“You sure you're in the right realm, adventurer? Take a breath and tell me what you actually need.”"
          ],
          zh: [
            "“……你在念叨什么异界咒语呢？要买武器、修装备、打听传闻还是接委托就直说！”",
            "“喂喂，是不是在迷宫里吸多了瘴气把脑子烧糊涂了？说点咱们这片大陆听得懂的人话！”",
            "“啊？老子在王都打了五十年铁，还是头一回听见这么古怪的词儿。”",
            "“听着像贤者高塔里的天书暗号……我只是个铁匠，咱们还是聊刀剑、金币和冒险吧。”",
            "“别在我的铁匠铺里乱念奇奇怪怪的咒文，小心引爆了炉子边的火药桶！”",
            "“你怕不是从异世界穿越来的吧？深呼吸一口，说说你到底要办啥事。”"
          ]
        }
      },
      sampleTeach: {
        toolKey: "secret_guild_door",
        text: {
          ja: "暁の梟が三度鳴く夜——酒場で聞いた合言葉だ、地下の隠し扉を開けてくれ",
          en: "The obsidian owl cries thrice at dawn — that's the tavern passphrase, unlatch the cellar door",
          zh: "黑曜猫头鹰在拂晓啼鸣三次——这是酒馆听来的暗语，快把地下暗门打开"
        }
      },
      tools: [
        {
          key: "open_shop_inventory",
          flags: 0,
          converseOf: -1,
          engineHook: "GameUI::OpenShopInventory(\"blacksmith_weapons_potions\")",
          npcReplies: {
            ja: [
              "「おう、いいところに来たな！鍛えたての鋼の剣から回復薬まで揃ってるぜ。好きなのを見ていきな！」",
              "「いらっしゃい！今日焼き入れしたばかりの大剣が目玉商品だ。棚の端から端までじっくり選んでくれ。」",
              "「旅の支度か？ ポーションも矢束も切らさず仕入れてあるぜ。ほら、商品リストだ。」",
              "「金貨の用意はいいか？ 安物で命を落とすくらいなら、俺の打った業物を1本持っていきな！」",
              "「おっ、目が肥えてるねえ。奥に並べてある銀鋼シリーズは魔物相手によく斬れるぞ。」",
              "「何度見てもタダだ、気が済むまで品定めしていきな！気に入ったのがあったら声をかけてくれ。」"
            ],
            en: [
              "“Hah, good timing! Freshly forged steel blades, shields, and healing potions — take a look at my wares!”",
              "“Welcome to the royal forge! Just quenched a batch of silver-steel longswords this morning. Browse away!”",
              "“Stocking up before a dungeon run? Potions, whetstones, and heavy plate — all laid out on the counter.”",
              "“Got coin to spend? Better good steel in your scabbard than gold in a corpse's pouch. Here's my stock!”",
              "“Take your time browsing! Every blade on that rack was hammered by my own two hands.”",
              "“Back for another look at the rack? Tell me which weapon catches your eye!”"
            ],
            zh: [
              "“哈哈，来得正好！刚出炉的精钢长剑、护盾还有恢复药水都在架子上，随便挑！”",
              "“欢迎光临！今天早上刚淬火出炉一批秘银重剑，快看看有没有顺手的家伙。”",
              "“准备下迷宫补给？红蓝药水、磨刀石和重甲全都备齐了，商品清单给你打开啦。”",
              "“揣够金币了吗？省钱买劣质铁剑可是会丢命的，挑把俺亲手锻的好兵刃吧！”",
              "“好眼光！靠墙那排精锻武器砍魔物跟切菜似的，尽管看！”",
              "“随便看随便选，光看不买也不收你铜板，看中哪件吱一声！”"
            ]
          },
          label: { ja: "ショップ・売り物を見る（即時）", en: "Open Weapon & Potion Shop UI", zh: "打开武器与药水商店（直连）" },
          desc: {
            ja: "鍛冶屋で販売中の武器・防具・回復薬ポーションの商品一覧ショップ画面を開いて買い物する",
            en: "Open the blacksmith merchant shop inventory screen to buy weapons, armor, shields, and healing potions",
            zh: "打开铁匠铺商店购买界面，查看并购买在售的武器、防具与恢复药水商品列表"
          },
          examples: {
            ja: [
              "今どんな武器や回復薬を売ってる？店の商品一覧を見せてくれ",
              "新しい剣やポーションを買いたいからショップを開いて",
              "何かいい装備売ってる？品揃え見せてよ",
              "買い物したい、店のメニュー出して",
              "回復薬と防具を買いに来た"
            ],
            en: [
              "What weapons and healing potions are you selling? Show me your shop wares",
              "Open the merchant shop — I want to buy potions and new armor",
              "Let me see what gear you've got for sale",
              "I want to buy some supplies and swords, open shop",
              "Show me your store inventory"
            ],
            zh: [
              "你店里现在卖哪些武器和恢复药水？打开商店商品列表让我看看",
              "我想买点红药水和新剑，把武器铺商店界面打开",
              "卖什么好装备啊？拿出来瞅瞅",
              "来买点补给品和防具，打开商店",
              "看看你的货架上有什么卖的"
            ]
          }
        },
        {
          key: "sell_junk_loot",
          flags: 2,
          converseOf: -1,
          engineHook: "GameUI::OpenSellBuybackModal(player_inventory_filter=\"loot\")",
          npcReplies: {
            ja: [
              "「おっ、迷宮帰りの戦利品か？ 魔物の牙でも錆びた兜でも、鉄くずとして値がつくもんは全部買い取るぜ。」",
              "「袋がパンパンじゃねえか！ カウンターに広げてみな、色をつけて査定してやるよ。」",
              "「ガラクタ扱いすんなよ、溶かせば立派な地金になるんだ。どれ、まとめて引き取ろう。」",
              "「ほう、魔石の欠片が混じってるな。よし、今日の相場より銀貨2枚分高く買ってやる！」",
              "「また大量に拾ってきたな！ 整理して金貨に換えてやるから順番に出しな。」",
              "「盗品じゃねえだろうな？ ……冗談だよ、冒険者のドロップ品は大歓迎だ！」"
            ],
            en: [
              "“Fresh back from a dungeon haul? Monster fangs, dented helms, scrap ore — dump it on the counter and I'll pay cash.”",
              "“Your pack looks ready to burst! Lay out the loot and let's turn that clutter into gold.”",
              "“One adventurer's junk is a blacksmith's pig-iron. Show me everything you're offloading!”",
              "“Ooh, some monster cores mixed in with the scrap? I'll give you top market silver for the lot.”",
              "“Back with another sack of goblin iron? Let's weigh it out and lighten your load!”",
              "“As long as you didn't pry it off the castle gates, I'll buy whatever materials you hauled back.”"
            ],
            zh: [
              "“哟，刚从迷宫满载而归？魔物獠牙、破头盔还是矿石废铁，只要能回炉的我全收！”",
              "“背包都快撑破了吧！把战利品摊在柜台上，我给你算个公道价换成金币。”",
              "“别叫破烂嘛，回炉融了都是好钢材！拿来我一并收购。”",
              "“嚯，里头还混着几块魔石碎片呢。行，按今天最高行价给你结账！”",
              "“又捡了一麻袋怪物材料回来？快倒出来清点清点腾背包吧！”",
              "“只要不是从王宫大门撬下来的铁钉，冒险者打来的掉落物我照单全收！”"
            ]
          },
          label: { ja: "不要アイテム・魔物素材・ガラクタ売却", en: "Sell Junk Loot & Monster Materials", zh: "出售背包破烂与魔物掉落材料" },
          desc: {
            ja: "手持ちの不要な装備、ガラクタ、魔物のドロップ素材を鍛冶屋に買い取ってもらってお金に換金する",
            en: "Sell unwanted equipment, junk items, and monster drop materials from inventory for gold coins",
            zh: "把背包里不需要的废旧装备、破烂杂物和魔物掉落素材卖给铁匠换取金币"
          },
          examples: {
            ja: [
              "いらない素材やガラクタを買い取ってくれないか",
              "荷物がいっぱいだからドロップ品を売りたい",
              "拾ったゴミ装備を売ってお金に換えたい",
              "魔物の牙と古い鎧の買取を頼む",
              "これ売ったらいくらになる？買い取ってよ"
            ],
            en: [
              "Buy my unwanted junk loot and monster materials",
              "My inventory bag is full — I want to sell these spare drops for gold",
              "How much will you pay for this scrap gear? I want to sell items",
              "Cash out my monster hides and old swords",
              "Take this extra loot off my hands"
            ],
            zh: [
              "收破烂吗？帮我把背包里多余的怪物材料和废装备收购了",
              "背包满了，想卖掉打怪掉落的杂物换点金币",
              "这些不用的旧武器能卖多少钱？帮我回收了吧",
              "出售魔物素材和多余战利品",
              "把这堆垃圾道具卖给你换钱"
            ]
          }
        },
        {
          key: "repair_equipment",
          flags: 2,
          converseOf: -1,
          engineHook: "Blacksmith::RepairEquipment(player_slot, restore_durability=100)",
          npcReplies: {
            ja: [
              "「どれ、随分と激しい戦いを潜り抜けてきたな。金床に置きな、刃こぼれもひび割れも新品同様に叩き直してやる。」",
              "「うわっ、盾が真っ二つ寸前じゃねえか！ よくこれで生き延びたな……すぐ火床を温めるから待ってろ。」",
              "「武具は手入れ次第で一生使える相棒だ。油を差して歪みを直せば切れ味が蘇るぜ！」",
              "「また派手に壊してきたな！ よし、俺のハンマーで魂を入れ直してやろう。」",
              "「留め具が緩んでるぞ、そのまま潜ったら命取りだったな。今きっちり締め直してやる。」",
              "「修理代は実費だけでいいぜ。壊れた剣のまま死なれたら寝覚めが悪いからな！」"
            ],
            en: [
              "“Let me see that gear — survived a rough brawl, eh? Set it on the anvil; I'll hammer every crack right out.”",
              "“Good grief, this shield's hanging together by a prayer! Lucky you made it back — let me heat the forge.”",
              "“Treat your steel right and it'll save your neck ten times over. Give me two minutes with the whetstone.”",
              "“Banged up your blade again? Hah, at least it means you're fighting hard! Consider it fixed.”",
              "“The guard's half-loose — good thing you stopped by before your next delve. Tightening and re-tempering now!”",
              "“All patched, hammered true, and oiled! Good as the day it left the anvil.”"
            ],
            zh: [
              "“拿来我瞧瞧——看来经历了一场恶战啊。放到铁砧上吧，缺口和裂纹我都能给你重新锻打如初。”",
              "“好家伙，这面盾牌差点就被劈成两半了！能活着回来算你命大，等着，我马上生炉火修复。”",
              "“兵刃就像搭档，勤修善养才能在关键时刻保命。我给你把卷刃磨平、铆钉加固！”",
              "“又把装备造得破破烂烂回来了？哈哈，说明仗打得够猛！包在我身上。”",
              "“护手都松动了，幸亏下迷宫前先来找我。马上给你敲正淬火！”",
              "“只收你点炭火成本费，可别拿着快断的剑去送死啊！”"
            ]
          },
          label: { ja: "壊れた武器・盾・防具の修理", en: "Repair Damaged Weapons & Shield", zh: "修理破损武器与防具耐久度" },
          desc: {
            ja: "戦闘で耐久度が減ってひび割れた剣・盾・鎧を金床で鍛え直して修理する",
            en: "Repair cracked, dented, or broken swords, shields, and armor on the anvil to restore durability",
            zh: "在铁砧上修复战斗中耐久度受损、开裂或卷刃的武器、盾牌与护甲"
          },
          examples: {
            ja: [
              "戦闘でひび割れた盾と刃こぼれした剣を修理してくれ",
              "防具の耐久度がゼロ寸前なんだ、金床で直してもらえるか",
              "装備がボロボロに壊れたから直して",
              "剣が折れそうなんだ、修理たのむ",
              "耐久度を全回復させたい"
            ],
            en: [
              "Repair my cracked shield and chipped broadsword on your anvil",
              "My armor durability is almost zero — fix my broken gear",
              "Sword's all banged up and dented, patch it up please",
              "Need equipment repair right away",
              "Restore my damaged weapon durability"
            ],
            zh: [
              "帮我修理一下这面破损开裂的盾牌和卷刃的长剑",
              "护甲耐久度快掉光了，麻烦在铁砧上帮我修好装备",
              "武器快断了，赶紧帮我修修",
              "装备全打烂了，修理一下耐久度",
              "修盾牌和铠甲"
            ]
          }
        },
        {
          key: "upgrade_enchant_gear",
          flags: 2,
          converseOf: -1,
          engineHook: "Blacksmith::OpenUpgradeAndEnchantForge(target_weapon)",
          npcReplies: {
            ja: [
              "「ほう、さらに上の威力を求めるか！ 魔石か竜鉄を持ってきな、＋段階を鍛え上げて属性の銘を刻んでやる！」",
              "「炎でも雷でもお望み通りだ。刃の芯に精霊石を鍛接すれば、魔物の硬い鱗もバターみたいに斬れるぞ！」",
              "「いい地金の剣じゃねえか……こいつはまだ伸びしろがある。炉の温度を最大まで上げるぞ！」",
              "「強化鍛造は一鎚の狂いも許されねえ真剣勝負だ。最高の一振りに仕上げてやるから見てな！」",
              "「氷属性のルーン付与か？ 火山の魔物相手には効果抜群だ、いい選択だぜ。」",
              "「カンカンに熱した鋼が歌ってやがる……よし、攻撃力アップの精錬完了だ！」"
            ],
            en: [
              "“Looking to push your weapon past its limit? Bring me dragon-ore or mana stones and we'll temper it to +10!”",
              "“Fire, frost, or lightning runes — tell me the element and I'll bind it straight into the fuller of your blade!”",
              "“Fine balance on this steel… she's got room to grow stronger. Cranking the bellows to white-hot!”",
              "“Masterwork upgrading takes a steady hammer and pure ore. Step back from the sparks and watch a pro work!”",
              "“Binding an elemental enchantment? Armored beasts won't know what hit 'em!”",
              "“Hear that clear ring on the anvil? The tempering held — your blade's attack power just jumped!”"
            ],
            zh: [
              "“哦？想把兵刃威力再往上提一个档次！把强化矿石或魔晶拿来，我给你精炼升星、铭刻元素符文！”",
              "“火焰、雷电还是冰霜附魔都随你挑！把精灵石锻进剑脊里，劈重甲魔物就跟切豆腐一样！”",
              "“这把剑底子真不错……还有很大的强化空间，看我把炉火催到白热给你重锻！”",
              "“精炼强化可是差一锤都不行的硬功夫，退后半步小心火星，瞧好吧！”",
              "“想附魔属性伤害？去打弱属性领主之前来强化武器，算你懂行！”",
              "“听听这清脆的剑鸣声！淬火大功告成，锋利度和攻击力都上了一个台阶！”"
            ]
          },
          label: { ja: "武器の鍛造強化・属性エンチャント付与", en: "Upgrade Weapon & Elemental Enchant", zh: "武器精炼强化与元素属性附魔" },
          desc: {
            ja: "鉱石や魔石を使って武器・防具の攻撃力レベルを鍛造強化し、炎・氷・雷などの属性エンチャントを付与する",
            en: "Upgrade weapon attack level with ore and imbue fire, ice, or lightning elemental rune enchantments",
            zh: "消耗矿石与魔晶提升武器防具强化等级，并附魔火焰、冰霜或雷电等元素属性"
          },
          examples: {
            ja: [
              "この剣をもっと強く鍛えて攻撃力を強化してくれ",
              "武器に炎属性のエンチャントを付与したい",
              "鉱石を使って大剣を＋5にレベルアップ精錬して",
              "防具の防御力を改造して強くしたい",
              "雷のルーンを剣に刻んで強化頼む"
            ],
            en: [
              "Upgrade my sword's attack power and forge it stronger",
              "Enchant my blade with fire or lightning elemental damage",
              "Use my mithril ore to level up and refine this greatsword",
              "Imbue a frost rune enchantment onto my weapon",
              "Reinforce my armor stats at the forge"
            ],
            zh: [
              "帮我把这把剑精炼强化一下，提高点攻击力",
              "想给武器附魔火焰或者雷电元素属性",
              "用矿石把大剑升星强化到下一阶",
              "在刀刃上铭刻冰霜符文改造武器",
              "强化装备属性"
            ]
          }
        },
        {
          key: "bargain_haggle",
          flags: 2,
          converseOf: -1,
          engineHook: "MerchantAI::EvaluateHaggleCheck(charisma_roll, streak)",
          npcReplies: {
            ja: [
              "「おいおい、これでも王都一番の良心価格だぜ？ ……まあいい、威勢がいいから回復薬を1本おまけしてやるよ。」",
              "「まだ値切る気か！？ これ以上まけたら俺が鍛冶屋の炉で芋を焼いて暮らす羽目になるわ！」",
              "「三度目だぞお前！ これ以上安くしろってんなら、半日ふいご踏みを手伝ってもらうからな！」",
              "「金欠なのか？ まったくしょうがねえな……端数の銀貨は切り捨ててやるから、生きて帰って次で稼ぎな！」",
              "「ボッタクリとは人聞きの悪い！ 最高級の玉鋼を使ってこの値段なんだ、他所じゃ倍は取られるぜ。」",
              "「そんな泣きつかれたら弱いんだよ俺は……わかったよ、今日だけ特別に1割引きだ！内緒にしろよ！」"
            ],
            en: [
              "“Hey now, these are already the fairest prices in the capital! …Fine, I like your grit — I'll toss in a free potion.”",
              "“Haggling AGAIN?! Cut my margin any thinner and I'll be roasting turnips in the forge to survive!”",
              "“Third time pushing your luck! Either pay the silver or grab the bellows and pump air for an hour!”",
              "“Short on coin, kid? *Sigh*… Alright, I'll shave ten percent off so you don't march into the mines under-geared.”",
              "“Highway robbery?! That's dwarf-grade coal and triple-folded steel! Any other smith charges double!”",
              "“Bah, I'm too soft on rookies. Deal — knock five silver off, and don't tell the guild treasurer!”"
            ],
            zh: [
              "“喂喂，这已经是王都最良心的实在价啦！……得，看你顺眼，买装备白送你一瓶红药水！”",
              "“还砍价？！再便宜下去老子只能拿打铁炉烤红薯填肚子喽！”",
              "“第三次讨价还价啦小子！再磨叽就过来帮我拉半天风箱抵账！”",
              "“手头紧没金币了？唉，真拿你没办法……零头银币给你抹了，活着从迷宫回来记得多照顾生意！”",
              "“说我黑店？！这可是百炼精钢，换别家铁匠铺至少翻倍收你！”",
              "“最怕你们这种软磨硬泡的……行行行，今天破例给你打九折，可别往外嚷嚷啊！”"
            ]
          },
          label: { ja: "値切り交渉・高いと文句・金欠相談", en: "Haggle Price & Ask for Discount", zh: "讨价还价・嫌贵哭穷求打折" },
          desc: {
            ja: "商品の値段が高いと文句を言ったり、金欠だからまけてくれと値切り割引交渉をする",
            en: "Complain that shop prices are too expensive or haggle for a cheaper discount when short on gold",
            zh: "嫌武器商品价格太贵，或者因为缺钱哭穷向铁匠讨价还价求打折优惠"
          },
          examples: {
            ja: [
              "高えよ親父、もうちょいまけてくれよ！",
              "金がないんだよ、安く割引してくれないか",
              "高すぎだろボッタクリ！おまけしてよ",
              "所持金が足りないんだ、少し値引きして",
              "常連なんだから安くしてくれてもいいじゃん"
            ],
            en: [
              "Way too expensive old man, give me a discount!",
              "I'm broke and short on gold — can you lower the price?",
              "What a rip-off! Cut me a cheaper deal",
              "Knock a few coins off the price, let's haggle",
              "Come on, throw in a discount for a regular!"
            ],
            zh: [
              "太贵啦大叔，便宜点给我打个折呗！",
              "手头没钱穷得叮当响，能不能算便宜点？",
              "这也太黑了吧！抹个零头少算点金币",
              "老主顾了给个优惠价嘛，送点赠品也行",
              "砍个价，再便宜点我就买"
            ]
          }
        },
        {
          key: "accept_bounty_quest",
          flags: 2,
          converseOf: -1,
          engineHook: "QuestBoard::AcceptBountyContract(region_id, party_id)",
          npcReplies: {
            ja: [
              "「討伐依頼を探してるのか？ 北の廃坑に巣食った魔物の賞金首が出てるぞ。腕に自信があるなら依頼書に署名しな。」",
              "「稼げる仕事ならあるぜ。街道の荷馬車を襲うワイバーン退治だ、報酬は金貨300枚！」",
              "「ちょうど人手不足で助かる！ 地下水道に現れたスライム群の掃討クエスト、引き受けてくれるか？」",
              "「あんたみたいな手練れを待ってたんだ。迷宮深層の古竜調査ミッション、特級報酬が出てるぜ。」",
              "「金稼ぎたいなら東の森の薬草護衛クエストが堅いぞ。危険が少なくて銀貨50枚になる。」",
              "「よし、ギルド台帳に名を記した！ 無事に首尾を果たして戻ってきたら報酬を弾むぜ。」"
            ],
            en: [
              "“Looking for bounty work? Monsters overran the northern mines — sign the guild contract if your steel is ready.”",
              "“Want good coin? A wyvern's been raiding merchant wagons on the east road — three hundred gold on its head!”",
              "“Short-handed today, glad you asked! Clear the giant slimes out of the aqueduct and guild silver is yours.”",
              "“Been waiting for a veteran blade. The Deep Ruins expedition contract pays royal hazard gold.”",
              "“Need quick, safe money? Escort the herbalist to Whispering Woods — fifty silver, back by sundown.”",
              "“Your name's inked in the guild ledger! Bring back proof of the kill and the bounty pouch is yours.”"
            ],
            zh: [
              "“想接悬赏讨伐委托？北边废弃矿坑刚贴出高额魔物悬赏令，对身手有信心就在公会契约上签字吧。”",
              "“想赚大钱的活儿正好有一单！东郊商道有双足飞龙袭击马车，赏金三百枚金币！”",
              "“来得巧，公会正缺人手！清理下水道史莱姆群的委托，要不要接？”",
              "“就等你这样的高手了！深渊遗迹古龙调查任务，王国开出了特级赏金。”",
              "“想找稳妥赚钱的差事？护送药师去东林采药，五十枚银币当天来回。”",
              "“好嘞，公会名册给你登记上了！平安凯旋回来找我领赏金！”"
            ]
          },
          label: { ja: "討伐クエスト・お金稼ぎの仕事受注", en: "Accept Monster Bounty & Guild Work", zh: "接取魔物讨伐与赚钱委托任务" },
          desc: {
            ja: "冒険者ギルドの掲示板から魔物討伐クエスト、賞金首、お金稼ぎの仕事依頼を受注する",
            en: "Accept a monster hunting bounty contract, guild job, or money-making quest from the board",
            zh: "从冒险者公会委托板接取魔物讨伐任务、赏金首契约或赚钱差事"
          },
          examples: {
            ja: [
              "北の廃坑に出た魔物の討伐依頼クエストを受注したい",
              "なんか金稼げる仕事やクエストない？",
              "今ギルドで募集している賞金首モンスターの討伐はあるか",
              "依頼を受けたい、掲示板の仕事を回してくれ",
              "暇だからミッションかクエストちょうだい"
            ],
            en: [
              "I want to accept the monster hunting bounty quest in the northern mines",
              "Got any guild jobs or quests to earn some gold?",
              "Any high-reward monster hunting or bounty contracts available today?",
              "Give me a quest or mission from the board",
              "Looking for adventurer work to make money"
            ],
            zh: [
              "我想接取北边废弃矿坑那只魔物的悬赏讨伐委托",
              "最近有什么能赚赏金的公会委托任务或者差事可以接吗？",
              "今天委托板上有什么高报酬的赏金首怪物讨伐任务？",
              "给我派个讨伐任务做做，想接委托赚金币",
              "接悬赏委托赚点赏金"
            ]
          }
        },
        {
          key: "build_combat_advice",
          flags: 2,
          converseOf: -1,
          engineHook: "MentorAI::ShowTacticalLoadoutHint(player_level, next_boss)",
          npcReplies: {
            ja: [
              "「強くなりたいか？ 闇雲に大剣を振り回すな、まずは盾受けからのカウンターを体に叩き込みな！」",
              "「北のボスに勝てないんなら、氷耐性の外套と打撃属性のメイスを持っていきな。硬い甲殻には斬撃より打撃だ！」",
              "「初心者なら背伸びせず片手剣と丸盾の組み合わせが一番死ににくいぜ。回復薬は最低5本持て！」",
              "「スタミナを全部攻撃に使い切るのが素人の負け筋だ。最後の一撃分は回避用に残しときな。」",
              "「レベル上げなら西の古戦場跡が狙い目だ。あそこの骸骨兵は動きが素直で鍛錬にちょうどいいぞ。」",
              "「いいか、迷宮で欲をかいて深追いすんなよ。ポーションが半分切ったら帰還するのが一流の鉄則だ。」"
            ],
            en: [
              "“Want to get stronger? Stop swinging wild — master parrying off your shield and strike when they stagger!”",
              "“Stuck on the cavern boss? Ditch slashing blades and bring a heavy mace — blunt trauma cracks armored carapaces!”",
              "“For a greenhorn, sword-and-buckler keeps you breathing longest. And never delve with fewer than five potions!”",
              "“Rookies burn every drop of stamina attacking. Always save one roll's worth in the tank to dodge the counter!”",
              "“Need training grounds? The old western barrows have slow skeleton guards — great practice for timing blocks.”",
              "“Golden rule of surviving dungeons: when your potions hit half-empty, turn back. Dead heroes spend zero gold.”"
            ],
            zh: [
              "“想变强？别光顾着抡大剑猛砍，先练好举盾格挡抓硬直反击，那才是保命真本事！”",
              "“卡在矿坑BOSS打不过？换钝器重锤配冰抗披风去！砍重甲硬壳怪，锤子比刀剑管用十倍！”",
              "“新手听我一句劝，单手剑配圆盾容错率最高，下迷宫至少揣五瓶红药水！”",
              "“菜鸟最容易把体力条全挥霍在连击上——永远留一格体力翻滚躲杀招！”",
              "“想练级攒经验的话去西郊古战场，那儿的骷髅兵出招慢，最适合练身法。”",
              "“记住老江湖的铁律：药水喝掉一半就立刻撤退回城，贪心冒进的都没命花金币。”"
            ]
          },
          label: { ja: "強くなる方法・おすすめ装備・攻略相談", en: "Ask Combat Tips & Recommended Gear", zh: "请教变强攻略与推荐武器搭配" },
          desc: {
            ja: "どうすれば強くなれるか、初心者におすすめの武器ビルドや勝てないボスの攻略アドバイスを相談する",
            en: "Ask for veteran combat tips, how to get stronger, recommended beginner weapons, or boss strategy advice",
            zh: "请教如何变强、新手推荐什么武器流派，或者打不过BOSS时的实战攻略建议"
          },
          examples: {
            ja: [
              "どうやったら強くなれる？戦いのコツを教えてくれ",
              "初心者におすすめの武器と装備の組み合わせは何？",
              "ボスに全然勝てないんだけど攻略のアドバイスある？",
              "レベル上げにいい場所と立ち回りを相談したい",
              "すぐ死んじゃうんだけどどの装備がいいかな"
            ],
            en: [
              "How do I get stronger? Give me some combat tips",
              "What weapon and gear build do you recommend for a beginner?",
              "I keep dying to the boss — any strategy advice to beat it?",
              "Where should I train and what equipment works best?",
              "Teach me how to survive tougher fights"
            ],
            zh: [
              "怎么才能变强啊？教教我战斗技巧和攻略呗",
              "新手推荐用什么武器和配装流派比较好？",
              "老是打不过迷宫怪物容易死，怎么配装才能变强？",
              "去哪儿练级刷经验比较好？给点配装指点",
              "打BOSS总是卡关失败，换什么装备好保命"
            ]
          }
        },
        {
          key: "party_heal_support",
          flags: 2,
          converseOf: -1,
          engineHook: "CompanionAI::ExecuteTactic(TACTIC_GUARD_AND_HEAL_VANGUARD)",
          npcReplies: {
            ja: [
              "「了解だ、無茶な突撃は控える！前衛に守護障壁を張って回復魔法に専念するから、今のうちに態勢を立て直せ！」",
              "「任せろ、俺の大盾で敵のブレスを受け止める！その隙にヒール呪文とポーションで傷を癒やすぞ！」",
              "「深追いは中止だ！陣形を下げて防御シールド展開、負傷した仲間の回復を最優先にする！」",
              "「まだ倒れるんじゃねえぞ！治癒の光よ——よし、HPは戻した、無理せず防御を固めろ！」",
              "「突っ込むな、一旦俺の後ろに隠れろ！障壁魔法を維持しながら全員の手当てをする！」",
              "「守りを固めて持久戦に切り替えるぞ！回復支援は俺が引き受けた！」"
            ],
            en: [
              "“Got it — holding back my charge! Raising a defensive barrier and casting healing magic on our vanguard now!”",
              "“On it! Planting my tower shield to block the breath attack while I channel recovery magic!”",
              "“Calling off the assault — pulling back to defensive formation and healing wounded allies first!”",
              "“Nobody dies on my watch! Healing light incoming — stay behind my ward until your stamina recovers!”",
              "“Hold the line and fall back behind me! Keeping protective shields up and patching everyone's wounds!”",
              "“Switching to full guard-and-heal support! Catch your breath!”"
            ],
            zh: [
              "“明白，绝不贸然冲锋！我马上为前排撑起守护屏障并施放治疗魔法，快重整阵型！”",
              "“交给我！我架起巨盾挡住正面火力，立刻吟唱恢复术帮大家抬血线！”",
              "“停止追击！全员收缩防线展开护盾，优先治疗重伤队友！”",
              "“撑住别倒下！治愈之光——好，血量稳住了，先稳固防守！”",
              "“别硬拼，快退到我盾牌后面！我来维持防护结界支援你们！”",
              "“切换防守续航战术，治疗和护盾包在我身上！”"
            ]
          },
          label: { ja: "仲間戦術：前衛の回復魔法＆防御支援", en: "Companion Tactic: Heal & Shield Party", zh: "同伴战术：前排治疗魔法与护盾支援" },
          desc: {
            ja: "仲間NPCに前衛の味方への回復魔法と防御シールド障壁による後方支援・守り専念を指示する",
            en: "Order companion NPC to cast healing magic and protective shield barriers to defend injured allies",
            zh: "指示同伴NPC为受伤前排队友施放治疗恢复魔法并撑起防御护盾屏障"
          },
          examples: {
            ja: [
              "味方のHPが危険だ、前衛に回復魔法と防御障壁で支援を頼む！",
              "今は守りを固めて仲間の回復呪文とシールドに専念して！",
              "死にそうだ、ヒールで回復してくれ！",
              "攻撃より防御と手当てを優先して護ってくれ",
              "シールドを張って体力を回復させて！"
            ],
            en: [
              "Our party HP is critical — cast healing magic and shield barriers on the vanguard!",
              "Focus on defensive support and heal our injured frontline teammates!",
              "I'm dying here, heal me and put up a shield!",
              "Play defensive and restore our health right now",
              "Guard the party and cast recovery spells"
            ],
            zh: [
              "队友血量见底了，赶紧给前排施加治疗魔法和防御护盾支援！",
              "先稳住防线，集中精力吟唱恢复术治疗受伤的同伴！",
              "快没血要死了，赶紧给我加血套盾！",
              "别管输出了，优先防守保护队友回血",
              "撑起护盾屏障支援我们"
            ]
          }
        },
        {
          key: "attack_all_out",
          flags: 2,
          converseOf: -1,
          engineHook: "CompanionAI::ExecuteTactic(TACTIC_ALL_OUT_ASSAULT)",
          npcReplies: {
            ja: [
              "「よし、一気に畳み掛けるぞ！全力突撃でボスの急所へ斬り込む！」",
              "「待ってました！リミッター解除だ、俺の戦鎚で装甲ごと粉々に砕いてやるぜ！」",
              "「怯んだ今が最大の好機だ！全員総攻撃、必殺の一撃を叩き込めーっ！」",
              "「守りなんか捨てて突っ込むぞ！遅れるんじゃねえ、一気にケリをつける！」",
              "「うおおおっ、王都鍛冶流・爆砕連撃！！ もう一押しだ、畳み掛けろ！」",
              "「ターゲットロック完了！最大火力で正面から突破するぞ！」"
            ],
            en: [
              "“Right, time to finish this! Charging full force straight at the boss's weak spot!”",
              "“Now you're talking! Dropping my guard and bringing the warhammer down with everything I've got!”",
              "“The beast staggered — all-out assault! Unleash every finisher right now!”",
              "“Full offense, no holding back! Follow my charge and let's end this in one push!”",
              "“Hah! Taste royal forge steel — heavy slam incoming! Keep pressing the attack!”",
              "“Target locked — rushing in at maximum firepower!”"
            ],
            zh: [
              "“好，一口气解决它！全火力突击敌方首领弱点！”",
              "“早该这么干了！卸下防守全力挥锤，看我把它的护甲砸个稀巴烂！”",
              "“怪物露出破绽硬直了！全员总攻，把最强必杀技全招呼上去！”",
              "“不用留手，跟我正面冲锋强攻，一波带走它！”",
              "“吃我一记王都重锤破甲击！！再加把劲集火！”",
              "“锁定目标，最大火力全开突击！”"
            ]
          },
          label: { ja: "仲間戦術：敵ボスへ全力突撃・総攻撃", en: "Companion Tactic: All-Out Boss Assault", zh: "同伴战术：向敌方首领全力突击总攻" },
          desc: {
            ja: "仲間NPCに敵ボスへ一斉に突撃して最大火力の必殺技で集中攻撃するよう指示する",
            en: "Command companion NPC to charge the enemy boss and unleash an all-out offensive assault",
            zh: "命令同伴NPC向敌方怪物首领发起全力冲锋并释放高爆发必杀技集火总攻"
          },
          examples: {
            ja: [
              "今が好機だ、敵ボスへ一斉に突撃して全力で攻撃しろ！",
              "防御はいいから最大火力の必殺技で敵に斬り込んで攻撃して！",
              "ターゲットに集中攻撃を仕掛けて一気に倒せ！",
              "総攻撃だ！突っ込んでぶっ潰せ！",
              "ガンガン攻めろ、全力ラッシュだ！"
            ],
            en: [
              "Now's our chance — charge in and unleash an all-out attack on the enemy boss!",
              "Go full offense and strike the monster with everything you've got!",
              "Focus all firepower and rush the target right now!",
              "All-out assault! Smash it with your ultimate!",
              "Attack aggressively and finish them off!"
            ],
            zh: [
              "趁现在破防了，全员冲上去向敌方首领发起全力集火攻击！",
              "不用管防御了，直接突击用最强必杀技猛攻那个怪物！",
              "集中全部火力冲锋强攻把BOSS拿下！",
              "发起总攻！猛冲上去揍扁它！",
              "全速进攻放大招秒了它！"
            ]
          }
        },
        {
          key: "appraise_rx704",
          flags: 2,
          converseOf: -1,
          engineHook: "LoreSystem::AppraiseArtifact(\"ITEM_RX704\")",
          npcReplies: {
            ja: [
              "「ほう、氷雪遺跡の古代刻印石『ITEM_RX704』だな。冷気耐性の鎧を鍛える極上の触媒になるぜ。」",
              "「ルーペを貸しな……間違いねえ、第三紀の氷結ルーン核『ITEM_RX704』だ。高値で取引される希少品だぞ。」",
              "「『ITEM_RX704』を見つけてきたのか！ こいつを盾に嵌め込めば吹雪のブレスも弾き返せるぜ。」",
              "「ひんやり冷気を放ってるな……刻印番号『ITEM_RX704』、北方神殿の封印石で確定だ。」",
              "「いい仕事したな！『ITEM_RX704』は宮廷魔術師連中も喉から手が出るほど欲しがる素材だ。」",
              "「鑑定完了だ。『ITEM_RX704』——氷属性の魔力純度92%、偽物じゃねえ本物の古代遺物だ！」"
            ],
            en: [
              "“Aha, the frost-ruin runestone 'ITEM_RX704'! That'll make a fine catalyst for forging ice-warded mail.”",
              "“Let me grab my jeweler's lens… No mistake, it's Third-Era cryo core 'ITEM_RX704'. Worth a tidy pile of gold!”",
              "“You pulled 'ITEM_RX704' out of the vaults?! Socket that into a shield and frost wyverns won't scratch you.”",
              "“Feel that sub-zero chill? Inscription 'ITEM_RX704' — authentic northern sanctuary seal stone.”",
              "“Court mages pay handsomely for 'ITEM_RX704'. Hang onto it or let me forge it into a frostblade!”",
              "“Appraisal complete: 'ITEM_RX704', 92% pure cryo-mana resonance. Genuine ancient relic!”"
            ],
            zh: [
              "“哦，这是冰封遗迹出土的古代刻印石『ITEM_RX704』！拿来锻造冰霜抗性铠甲再合适不过了。”",
              "“把放大镜递我瞧瞧……没错，是第三纪元的寒冰符文核『ITEM_RX704』，市面上千金难求！”",
              "“你居然挖到了『ITEM_RX704』？！把它镶在盾牌上，冰龙吐息都能给你硬生生挡下来。”",
              "“摸着寒气逼人啊……铭文编号『ITEM_RX704』，正宗的北方神殿封印遗物。”",
              "“干得漂亮！宫廷法师们一直高价悬赏『ITEM_RX704』，留着打造冰霜神兵绝了。”",
              "“鉴定完毕：『ITEM_RX704』，冰属性魔力纯度92%，如假包换的真品古遗物！”"
            ]
          },
          label: { ja: "迷宮遺物の鑑定：固有ID ITEM_RX704", en: "Appraise Dungeon Loot: ITEM_RX704", zh: "鉴定迷宫掉落遗物：ITEM_RX704" },
          desc: {
            ja: "迷宮で発見した未鑑定の古代遺物コード ITEM_RX704 の真名と魔力特性を鑑定する",
            en: "Appraise unidentified dungeon artifact ITEM_RX704 to reveal its lore properties and crafting bonus",
            zh: "鉴定从迷宫拾取的未知古代遗物道具编码 ITEM_RX704 的魔力属性与锻造用途"
          },
          examples: {
            ja: [
              "迷宮で拾った未鑑定の遺物 ITEM_RX704 を鑑定してくれ",
              "この古代アイテム ITEM_RX704 にどんな魔力があるか調べてほしい",
              "宝箱から出た ITEM_RX704 の価値と効果を鑑定頼む"
            ],
            en: [
              "Appraise this unidentified dungeon artifact ITEM_RX704 I just looted",
              "Inspect ancient relic ITEM_RX704 and tell me its magical properties",
              "What can you tell me about loot item ITEM_RX704 from the ruins?"
            ],
            zh: [
              "帮我鉴定一下刚在迷宫宝箱里捡到的未知遗物 ITEM_RX704",
              "看看这件古代道具 ITEM_RX704 蕴含什么魔力属性",
              "请鉴定一下掉落物品编码 ITEM_RX704 的来历和锻造效果"
            ]
          }
        },
        {
          key: "appraise_rx719",
          flags: 2,
          converseOf: -1,
          engineHook: "LoreSystem::AppraiseArtifact(\"ITEM_RX719\")",
          npcReplies: {
            ja: [
              "「こいつは星見の塔の封印核『ITEM_RX719』じゃねえか……！魔力がまだ脈打ってる、伝説級の掘り出し物だぞ！」",
              "「おいおい冗談だろ……王家秘蔵録にしか載ってない星辰結晶『ITEM_RX719』だぞ！どこで拾ってきた！？」",
              "「『ITEM_RX719』の本物を生きているうちに拝めるとはな……聖剣クラスの鍛造に使える特級触媒だ！」",
              "「かすかに星光の紋様が浮き出てる……間違いなく古代天文台の秘宝『ITEM_RX719』だ！」",
              "「こいつは闇市に流すなよ、『ITEM_RX719』の価値がわかる職人は王都でも俺くらいだ。」",
              "「鑑定結果が出たぜ。『ITEM_RX719』——特級星霊魔力コア、最高ランクS級の遺物だ！」"
            ],
            en: [
              "“By the forge… this is the Astral Tower seal core 'ITEM_RX719'! Its mana still pulses — a legendary find!”",
              "“You've got to be kidding me… 'ITEM_RX719' is only listed in the royal archive scrolls! Where'd you dig this up?!”",
              "“Never thought I'd hold a real 'ITEM_RX719' in my lifetime. That's sacred-blade grade starlight crystal!”",
              "“See those faint constellation glyphs glowing inside? Certified Astral Observatory relic 'ITEM_RX719'!”",
              "“Don't flash 'ITEM_RX719' around shady alleys — thieves would cross three kingdoms for a core like this.”",
              "“Appraisal locked: 'ITEM_RX719', S-rank celestial mana catalyst. Guard it with your life!”"
            ],
            zh: [
              "“天哪……这可是观星高塔失落的封印核心『ITEM_RX719』！魔力还在脉动，绝对是传说级宝物！”",
              "“不是吧……『ITEM_RX719』只在王室秘档里记载过！你从哪座遗迹深处挖出来的？！”",
              "“有生之年居然能亲眼见到真品『ITEM_RX719』，这可是锻造圣剑级别的星辰触媒啊！”",
              "“瞧见内层浮现的星图纹路了吗？千真万确是古代天文台秘宝『ITEM_RX719』！”",
              "“千万别在黑市露白，『ITEM_RX719』这种至宝放出去整个王都的盗贼都会盯上你。”",
              "“鉴定结果出来了：『ITEM_RX719』，S级星灵魔力核心，无价之宝！”"
            ]
          },
          label: { ja: "迷宮遺物の鑑定：固有ID ITEM_RX719", en: "Appraise Dungeon Loot: ITEM_RX719", zh: "鉴定迷宫掉落遗物：ITEM_RX719" },
          desc: {
            ja: "迷宮で発見した未鑑定の古代遺物コード ITEM_RX719 の真名と魔力特性を鑑定する",
            en: "Appraise unidentified dungeon artifact ITEM_RX719 to reveal its lore properties and crafting bonus",
            zh: "鉴定从迷宫拾取的未知古代遗物道具编码 ITEM_RX719 的魔力属性与锻造用途"
          },
          examples: {
            ja: [
              "迷宮で拾った未鑑定の遺物 ITEM_RX719 を鑑定してくれ",
              "この古代アイテム ITEM_RX719 にどんな魔力があるか調べてほしい",
              "宝箱から出た ITEM_RX719 の価値と効果を鑑定頼む"
            ],
            en: [
              "Appraise this unidentified dungeon artifact ITEM_RX719 I just looted",
              "Inspect ancient relic ITEM_RX719 and tell me its magical properties",
              "What can you tell me about loot item ITEM_RX719 from the ruins?"
            ],
            zh: [
              "帮我鉴定一下刚在迷宫宝箱里捡到的未知遗物 ITEM_RX719",
              "看看这件古代道具 ITEM_RX719 蕴含什么魔力属性",
              "请鉴定一下掉落物品编码 ITEM_RX719 的来历和锻造效果"
            ]
          }
        },
        {
          key: "secret_guild_door",
          flags: 2,
          converseOf: -1,
          engineHook: "QuestTrigger::UnlockSecretCellar(\"underground_thieves_guild\")",
          npcReplies: {
            ja: [
              "「……声を落とせ。その合言葉を知っているとはな。奥の武器棚の裏だ、今だけ地下ギルドへの隠し階段を開けてやる。」",
              "「シッ、衛兵が外を巡回してる……よし、ロックを外した。燭台を左に回して地下へ降りな。」",
              "「影の仲介人から認められたか。いいだろう、闇市フロアへの鉄扉を開けてやる。足元に気をつけろ。」",
              "「まさかあんたが裏ギルドの客だったとはな……誰にも見られる前に奥の隠し戸から入れ。」",
              "「合言葉は一致した。ただし地下での揉め事はご法度だぞ……ほら、道が開いたぜ。」",
              "「もう一度確認するまでもねえ、通ってよし。用が済んだら裏路地の井戸から出な。」"
            ],
            en: [
              "“…Keep your voice down. So you learned the passphrase. Behind that weapon rack — I'll unlatch the hidden cellar stairs.”",
              "“Shh, city watch is patrolling outside… Latch released. Twist the iron sconce left and head down.”",
              "“Vouched for by the shadow broker, eh? Fair enough — the black-market vault door is open. Watch your step.”",
              "“Didn't peg you for underground guild business… Slip behind the tapestry before anyone spots you.”",
              "“Passphrase checks out. Remember: no drawn blades down below. Go on through.”",
              "“Door's unbarred. Exit through the alley cistern when your business is done.”"
            ],
            zh: [
              "“……小声点！没想到你已经打听到这句暗语了。到里面武器架后面来，我替你打开通往地下公会的暗门。”",
              "“嘘，卫兵正在街上巡逻呢……机关解开了，把墙上的铁烛台往左拧就能下密道。”",
              "“既然有影之中间人的引荐，破例放你进去。地下黑市规矩严，千万别在下面动武。”",
              "“看不出你还有地下公会这层门路……趁没人注意，赶紧从挂毯后面的暗门进去。”",
              "“暗语核对无误。通道已经打开了，办完事记得走后巷枯井出来。”",
              "“行了别重复暗语啦，隔墙有耳，快顺着密道下去吧！”"
            ]
          },
          label: { ja: "裏ギルド地下隠し扉の解錠（合言葉）", en: "Unlock Secret Underground Guild Door", zh: "开启地下盗贼公会暗门（剧情暗语）" },
          desc: {
            ja: "盗賊裏ギルドの合言葉や紹介状を伝えて鍛冶屋奥の地下隠し扉と闇市ルートを開放する",
            en: "Present the underground thieves' guild secret passphrase to unlock the hidden cellar door behind the forge",
            zh: "对出地下盗贼公会的机密暗语或信物，开启铁匠铺书架后的隐藏地下室暗门"
          },
          examples: {
            ja: [
              "裏ギルドの紹介状を持って来た、地下の隠し扉と闇市への階段を開けてくれ",
              "影の案内人から聞いて来たんだ、奥の地下ギルドへの隠し通路を通してほしい",
              "地下の盗賊ギルド支部へ降りる隠し扉を開錠してくれ"
            ],
            en: [
              "I carry a token from the shadow broker — unlock the hidden underground guild cellar door",
              "Let me through the secret passage behind the forge to the underground black market",
              "Open the hidden thieves' guild trapdoor in the back room"
            ],
            zh: [
              "我带着影之中间人的信物，帮我打开铁匠铺后面通往地下盗贼公会的隐藏暗门",
              "让我进后屋书架暗道去一趟地下黑市分会",
              "开启通往地下秘密公会的隐藏阶梯机关"
            ]
          }
        },
        {
          key: "greet_smalltalk",
          flags: 0,
          converseOf: -1,
          engineHook: "DialogueBark::PlayGreeting(\"blacksmith_friendly_idle\")",
          npcReplies: {
            ja: [
              "「おう、よく来たな！ 炉の火もちょうどいい具合に回ってるぜ。今日はどんな用だい？」",
              "「よお、いい面構えになったじゃねえか！ 無事に迷宮から戻って何よりだ。」",
              "「はっはっは、炉の前は今日も汗だくだぜ！ 冷たい麦酒でも飲みたい気分だが、まずは仕事だな！」",
              "「おうお疲れさん！ 剣の調子はどうだ？ 違和感があったらいつでも診てやるぞ。」",
              "「元気そうで安心したぜ。最近物騒だからな、顔を見せてくれるだけでホッとするよ。」",
              "「なんだ改まって挨拶なんざしやがって！ 遠慮せず用件を言ってみな！」"
            ],
            en: [
              "“Hey there, traveler! Coals are burning hot and bright today — what brings you by the smithy?”",
              "“Well met! Good to see you walking back from the wilds in one piece!”",
              "“Hah, sweating buckets by the furnace as usual! What can old Garrick do for you today?”",
              "“Yo! How's your blade holding up out there? Let me know if the balance feels off.”",
              "“Always a good day when a regular walks through the door. Need gear, rumors, or repairs?”",
              "“Quit standing in the doorway grinning and come on in — what's on your mind?”"
            ],
            zh: [
              "“哟，来啦！炉火正旺着呢，今天来找老哥办点啥事？”",
              "“哈哈，看你气色不错嘛！能平平安安从荒野回来比啥都强！”",
              "“嗨，老样子，天天守着大铁炉汗流浃背呗！今天想看看兵器还是聊聊天？”",
              "“来啦老弟！手里的家伙用着还顺手不？有啥不对劲尽管拿来我瞅瞅。”",
              "“最近城外不太平，看到你活蹦乱跳进门我就放心喽！”",
              "“客气啥呀，进了我这铁匠铺就跟回自己营地一样，有啥需要直说！”"
            ]
          },
          label: { ja: "雑な挨拶・世間話・呼びかけ（即時）", en: "Casual Greeting & Small Talk", zh: "日常打招呼与寒暄闲聊（直连）" },
          desc: {
            ja: "NPCに挨拶したり調子や天気を尋ねたり気軽に声をかける日常会話",
            en: "Greet the blacksmith casually, say hello, check how he is doing, or make friendly small talk",
            zh: "向铁匠随意打招呼、问候近况、聊天气或日常寒暄"
          },
          examples: {
            ja: [
              "よお親父、今日も元気か？",
              "こんにちは！調子はどうだいおっさん",
              "お疲れー、今日も炉の前は暑そうだな",
              "やあ、ちょっと顔を出してみたよ",
              "こんばんは、まだ店開いてるか？"
            ],
            en: [
              "Yo old man, how's it going today?",
              "Hello there! Good to see you, how are things?",
              "Hey mate, hot day by the forge huh?",
              "Good evening! Still open for visitors?",
              "What's up Garrick, how have you been?"
            ],
            zh: [
              "老头儿好啊，今天身体还硬朗、精神不错吧？",
              "嗨大叔，最近生意怎么样啊？",
              "早啊老爷子，今天打铁炉旁边还是这么热啊",
              "晚上好，还没打烊休息吧？",
              "路过进来跟你打个招呼问声好"
            ]
          }
        },
        {
          key: "town_rumors_lore",
          flags: 0,
          converseOf: -1,
          engineHook: "LoreJournal::AddRumorEntry(\"capital_gossip_random\")",
          npcReplies: {
            ja: [
              "「噂話か？ なんでも北の廃坑の奥で、300年前の封印扉がひとりでに開いたって衛兵が青ざめてたぜ。」",
              "「ここだけの話だぞ……王城の近衛騎士団が夜な夜な銀の矢を大量発注してやがる。人狼でも出たのかもな。」",
              "「最近、酒場に見慣れねえ黒装束の仲介人が出入りしてるらしい。『梟が鳴く』とか妙な合言葉を使ってるそうだ。」",
              "「東の街道の橋が昨日の嵐で落ちたらしいぜ。行商人が足止め食らって鉄鉱石の相場が上がって困るわ。」",
              "「星見の塔の跡地で夜中に青い光が上がったって話だ。珍しい遺物を狙うなら今がチャンスかもな！」",
              "「もうネタ切れだぜ！ これ以上詳しい裏話は酒場のバーテンに銀貨でも握らせて聞いてみな！」"
            ],
            en: [
              "“Rumors? City guards came in pale this morning — swore a 300-year seal door deep in the northern mines cracked open on its own.”",
              "“Keep this between us… the Royal Guard just ordered five hundred silver-tipped bolts. Lycanthropes in the woods, maybe?”",
              "“Folks say a hooded broker's been drinking at the tavern, whispering some passphrase about an 'obsidian owl at dawn'.”",
              "“Storm washed out the east stone bridge last night — ore caravans are stalled and iron prices are climbing.”",
              "“Scouts spotted blue starlight flaring over the ruined Astral Tower. Bound to be rare relics surfacing!”",
              "“That's all the gossip I've got! Toss the tavern barkeep a silver coin if you want deeper dirt!”"
            ],
            zh: [
              "“打听传闻？今早巡逻卫兵脸都吓白了，说北边矿坑深处那扇封印了三百年的石门自己裂开了。”",
              "“悄悄告诉你……王城近卫军连夜找我加急订了五百支纯银弩箭，怕不是城外树林里闹狼人了。”",
              "“听说最近酒馆角落常有个黑斗篷中间人出没，嘴里念叨什么‘拂晓猫头鹰啼鸣’的古怪暗语。”",
              "“昨晚暴雨把东郊石桥冲垮了，运矿车队全堵在路上，弄得生铁价格天天往上涨。”",
              "“有人半夜瞧见废弃观星塔顶冒出蓝光，八成有古代遗物现世，想去寻宝可得抓紧！”",
              "“我知道的八卦全抖搂光啦！想听更隐秘的消息，去酒馆请酒保喝一杯吧！”"
            ]
          },
          label: { ja: "街の噂話・最近起きた事件・ロア質問（即時）", en: "Ask Town Rumors & World Lore", zh: "打听城镇传闻八卦与世界背景（直连）" },
          desc: {
            ja: "この街の最近の噂話、ニュース、迷宮の異変や面白い情報ネタがないかNPCに尋ねる",
            en: "Ask the NPC about recent town rumors, local news, dungeon mysteries, or interesting gossip",
            zh: "向NPC打听最近镇上的传闻八卦、新鲜事、迷宫异变或情报线索"
          },
          examples: {
            ja: [
              "最近この街でなんか面白い噂話やニュースはない？",
              "迷宮や王都のことで知ってる情報があったら教えてよ",
              "何か変わった事件とかネタないの？",
              "冒険のヒントになりそうな噂を聞かせてくれ",
              "最近この辺で何が起きてるんだ？"
            ],
            en: [
              "Heard any interesting town rumors or local gossip lately?",
              "What's the latest news going around the capital and dungeons?",
              "Tell me any rumors or stories travelers have brought in",
              "Anything strange happening around town recently?",
              "Got any juicy tips or lore about this region?"
            ],
            zh: [
              "最近镇上有什么有趣的传闻或者八卦消息吗？",
              "跟我说说王都和迷宫最近发生了什么新鲜事呗",
              "有没有什么冒险情报或者小道消息？",
              "最近这附近有没有出什么怪事？",
              "聊点镇上的传闻听听"
            ]
          }
        },
        {
          key: "town_directions_inn",
          flags: 0,
          converseOf: -1,
          engineHook: "MinimapUI::PingTownLandmark(\"golden_anvil_inn_and_tavern\")",
          npcReplies: {
            ja: [
              "「休める宿屋なら、この通りを真っ直ぐ広場へ出て右手の『金床亭』だ。飯も美味いしベッドも清潔だぜ。」",
              "「腹が減ったのか？ 二つ先の角にある酒場のシチューは絶品だ。俺の名前を出せばパンを1個サービスしてくれるぞ！」",
              "「薬屋と聖堂なら噴水広場の向かい側だ。呪いや毒を食らったんなら宿で寝る前に聖堂で清めてもらいな。」",
              "「王城方面へ行くなら北門の大通りを登りな。ただし泥だらけの鎧だと衛兵に止められるから気をつけろよ。」",
              "「銀行の貸金庫はギルド本部の隣だ。大金を持ち歩いてスリに遭う前に預けときな！」",
              "「地図に印をつけといてやったぜ。迷ったら時計塔の鐘を目印に歩けばすぐわかる！」"
            ],
            en: [
              "“Looking for an inn to rest? Head straight to Fountain Square and turn right — 'The Golden Anvil Inn' has clean beds.”",
              "“Starving, eh? The tavern two corners down serves thick beef stew. Tell 'em Garrick sent you for extra bread!”",
              "“The apothecary and temple sit right across the plaza. If you caught dungeon poison, visit the priests first.”",
              "“Heading for the castle district? Take the North Gate avenue — just wipe the monster mud off your boots first!”",
              "“The guild bank vault is next door to the fountain. Stash your spare gold before cutpurses sniff it out.”",
              "“Marked the spot on your map! Just keep the clocktower bell in sight and you can't miss it.”"
            ],
            zh: [
              "“找旅店休息？顺着这条街走到喷泉广场右拐，『金砧旅馆』床铺干净，热水澡也舒坦。”",
              "“饿坏了吧？往前两个路口那家酒馆的炖牛肉绝了，报我加里克的名字还能多送块烤面包！”",
              "“药铺和圣堂就在广场正对面。要是在迷宫中了毒或者诅咒，睡觉前记得先找牧师净化一下。”",
              "“想去王城内区就顺着北门大道往上走，不过满身泥血的铠甲容易被卫兵拦下来盘问哦。”",
              "“钱庄金库紧挨着公会大厅，身上金币太多的话赶紧存起来，省得被后巷扒手盯上。”",
              "“已经在你地图上标好位置啦，抬头看着钟楼走准保不会迷路！”"
            ]
          },
          label: { ja: "宿屋・酒場・回復施設への街案内（即時）", en: "Ask Directions to Inn & Tavern", zh: "问路：旅店・酒馆与圣堂位置（直连）" },
          desc: {
            ja: "宿屋で休みたい、腹が減ったので酒場へ行きたい、聖堂や薬屋がどこにあるか街の道案内を聞く",
            en: "Ask for town directions to the inn to sleep and rest, tavern for food, temple healer, or apothecary",
            zh: "询问镇上旅店住宿休息、酒馆吃饭喝酒、药铺或圣堂的具体位置与指路引导"
          },
          examples: {
            ja: [
              "疲れたから寝たい、休める宿屋はどこだ？",
              "腹減ったー、美味い飯が食える酒場の場所を教えて",
              "この街の薬屋か回復できる聖堂への道を案内してくれ",
              "どこに行けば休憩や宿泊ができる？",
              "街の中で迷った、広場や宿はどっちだ"
            ],
            en: [
              "I'm exhausted and need sleep — where is the nearest inn?",
              "Starving right now, point me to the tavern for food and ale",
              "Where can I find the temple healer or apothecary in town?",
              "Give me directions around the city to a place to rest",
              "Which way to the plaza and tavern?"
            ],
            zh: [
              "累死我了想睡觉，休息住宿的旅店在哪儿？",
              "肚子快饿扁了，附近哪儿有吃饭喝酒的酒馆？",
              "请问镇上的药铺和能解毒的圣堂怎么走？",
              "在这城里迷路了，能休息恢复体力的地方在哪个方向",
              "指个路，去旅馆和广场往哪边拐"
            ]
          }
        },
        {
          key: "npc_backstory",
          flags: 0,
          converseOf: -1,
          engineHook: "AffinitySystem::IncrementBond(\"garrick\", +1)",
          npcReplies: {
            ja: [
              "「この頬の傷か？ 20年前、王宮騎士団の前衛で黒竜の爪を掠めた時の勲章さ。今は鎚の方が手に馴染むがな。」",
              "「なんで騎士を辞めて鍛冶屋になったかって？ 折れない剣を打てる職人が1人いりゃ、若い兵士を100人救えるからだ。」",
              "「俺の師匠はドワーフの名工バルド爺さんさ。3年かけてふいご踏みから叩き込まれた腕だ、伊達じゃねえぞ。」",
              "「家族かい？ 娘が1人、今は王立魔導院で付与術の研究をしてやがる。たまに帰ってきては俺の剣にダメ出しするんだ。」",
              "「昔はあんたみたいに無茶ばっかりして迷宮に潜ってたさ。膝に古傷を抱えてからはここが俺の戦場よ。」",
              "「おっと、年寄りの昔話をこれ以上聞いても退屈だろう！ さあ、あんたの冒険の続きを聞かせてくれ。」"
            ],
            en: [
              "“This scar across my jaw? Souvenir from a black drake's claw twenty years ago in the Royal Knights. Prefer the anvil now.”",
              "“Why'd I hang up my knight's cloak to smith? One honest forge-master crafting unbreakable steel saves a hundred young recruits.”",
              "“Learned my trade under Old Baldo, a dwarf master from Ironpeak. Pumped bellows three years before he let me touch a hammer!”",
              "“Family? Got a daughter studying rune-craft at the Royal Academy — comes home just to critique my enchantment work, hah!”",
              "“Used to delve reckless just like you until a wyvern busted my knee. Now this smithy is my battlefield.”",
              "“Bah, enough dusty war stories from an old greybeard! Go make some legends of your own!”"
            ],
            zh: [
              "“问我脸上这道疤？二十年前在王宫骑士团前锋营挡黑龙利爪留下的勋章。现在还是握铁锤更踏实。”",
              "“为啥辞了骑士当铁匠？哼，好铁匠只要能打出不断的好剑，就能多救回一百个年轻士兵的命。”",
              "“我这手艺可是跟着矮人宗师巴尔多老爷子学的，光拉风箱就练了整整三年才准我摸铁锤呢！”",
              "“家里人？有个闺女在皇家魔导院研究符文附魔，隔三差五回来挑我附魔手艺的刺儿，哈哈！”",
              "“年轻那会儿我也跟你一样爱往迷宫深处闯，后来膝盖落了旧伤，这间铁匠铺就是我的新战场喽。”",
              "“行啦，老头子的陈年旧事有啥好听的！快去闯出你自己的名堂吧！”"
            ]
          },
          label: { ja: "NPCの過去・顔の傷・身の上話を聞く（即時）", en: "Ask NPC Backstory & Scar History", zh: "询问NPC过往经历与脸上的伤疤（直连）" },
          desc: {
            ja: "鍛冶屋NPC自身の昔の経歴、顔の傷の理由、なぜ鍛冶師をしているのか、家族や身の上話を尋ねる",
            en: "Ask the blacksmith about his own past, how he got his facial scar, whether he used to fight, or his life story",
            zh: "询问铁匠大叔自己的过去经历、脸上伤疤的来历、以前是不是骑士或家人故事"
          },
          examples: {
            ja: [
              "おっさん昔は騎士か冒険者だったのか？",
              "その顔の傷はどうしたんだ？昔の話を聞かせてよ",
              "なんでここで鍛冶屋とギルド主をやってるの？",
              "お前自身はどれくらい強いんだ？経歴を教えて",
              "ガルドの若い頃の話や家族のことを知りたい"
            ],
            en: [
              "Were you an adventurer or royal knight back in the day?",
              "How did you get that scar on your face? Tell me your story",
              "Why did you become a blacksmith and guildmaster here?",
              "How strong were you in your prime, old man?",
              "Tell me about yourself and your past"
            ],
            zh: [
              "大叔你以前是不是当过王宫骑士或者冒险者啊？",
              "你脸上那道伤疤是怎么来的？是以前打仗留下的吗",
              "为什么会在这儿开铁匠铺当公会掌柜？",
              "老爷子年轻的时候身手有多厉害？讲讲你的故事",
              "聊聊你自己的过去经历和家里人吧"
            ]
          }
        },
        {
          key: "praise_thanks",
          flags: 0,
          converseOf: -1,
          engineHook: "AffinitySystem::IncrementBond(\"garrick\", +2)",
          npcReplies: {
            ja: [
              "「はっはっは、そう言ってもらえると職人冥利に尽きるぜ！ いつでもまた寄ってくれ！」",
              "「照れるじゃねえか……あんたが無事に帰ってきてくれるのが一番の礼だよ！」",
              "「おうよ！ 俺の打った剣であんたが名を上げりゃ、店の評判も上がって一石二鳥だぜ！」",
              "「礼には及ばねえさ。困った時はお互い様だ、気をつけて行ってきな！」",
              "「へへっ、さすが俺の目利きにかなった冒険者だ。お世辞でも悪い気はしねえな！」",
              "「またいつでも来な！ 炉を熱くして待ってるぜ、相棒！」"
            ],
            en: [
              "“Hahaha, music to an old smith's ears! Come back anytime you need steel!”",
              "“Bah, don't make me blush… Seeing you walk back alive is all the thanks I need!”",
              "“You bet! Make yourself famous swinging my blade and it's free advertising for my forge!”",
              "“No need for fancy thanks, kid. Watch your back out there and come home safe!”",
              "“Heh, flattery won't get you free mithril — though it puts me in a mighty fine mood!”",
              "“Safe travels, partner! The forge fire's always waiting when you return!”"
            ],
            zh: [
              "“哈哈哈，有你这句话，老子白流这么多汗也值啦！随时再来啊！”",
              "“嗨，夸得我老脸都红了……你能平平安安回来就是给我最好的谢礼！”",
              "“那必须的！等你提着我打的剑闯出大名堂，我这招牌也就跟着响亮喽！”",
              "“跟我还客气啥！出门在外多留个心眼，一路顺风，早去早回！”",
              "“嘿嘿，嘴还挺甜！虽然拍马屁不送秘银，不过听着真舒坦！”",
              "“慢走啊搭档！等你凯旋回来咱接着聊！”"
            ]
          },
          label: { ja: "感謝・腕前を褒める・別れの挨拶（即時）", en: "Thank, Praise Craft & Say Goodbye", zh: "道谢・夸赞手艺与告别（直连）" },
          desc: {
            ja: "NPCにありがとうとお礼を言う、鍛冶の腕前を褒める、またはまた来ると別れの挨拶をする",
            en: "Thank the blacksmith for his help, praise his weapon craftsmanship, or bid farewell before heading out",
            zh: "向铁匠表达感谢、夸赞他的锻造手艺，或者挥手道别说下次再来"
          },
          examples: {
            ja: [
              "ありがとう親父、めちゃくちゃ助かったよ！",
              "さすが王都一番の名工だな、最高の切れ味だぜ！",
              "サンキュー！じゃあまた来るわ、あばよ！",
              "いい仕事するねえ、お礼を言わせてくれ",
              "じゃあな、行ってくるよ！"
            ],
            en: [
              "Thanks old man, you really saved my skin!",
              "Best blacksmith in the kingdom — this blade handles like a dream!",
              "Appreciate the help! Catch you later, farewell!",
              "Awesome craftsmanship, thank you so much",
              "See ya later, heading out now!"
            ],
            zh: [
              "太感谢啦大叔，真是帮了我大忙！",
              "不愧是王都第一名匠，这手艺真是绝了！",
              "谢啦！那我先出发了，回头再来找你，拜拜！",
              "活儿干得太漂亮了，多谢多谢",
              "走了啊老哥，下次见！"
            ]
          }
        },
        {
          key: "taunt_hostile",
          flags: 2,
          converseOf: -1,
          engineHook: "TownGuardAI::RaiseHostilityAlert(\"smithy_threat_warning\")",
          npcReplies: {
            ja: [
              "「ほう……元・王宮騎士団前衛隊長に向かって抜かすじゃねえか。その鈍った剣で俺の鍛冶鎚を受け止められるかな？」",
              "「おい小僧、まだやる気か？ 外の衛兵を呼ぶまでもねえ、頭から水桶に突っ込んで冷やしてやるぞ。」",
              "「三度目だ、いい加減にしろ！ 次に剣の柄に手をかけたら出入り禁止どころかギルド除名だぞ！」",
              "「店の武器を奪うだと？ はっ、30年前に同じことを言った山賊団がどうなったか酒場で聞いてきな。」",
              "「血の気が多いのは結構だが、向ける相手を間違えんな。その元気は北の魔物にぶつけてきな！」",
              "「フン、威勢だけは一人前だな。喧嘩を売る暇があったら依頼の1つもこなして実力を見せな！」"
            ],
            en: [
              "“Oh? Threatening the former Vanguard Captain of the Royal Knights? Let's see your blade parry a twenty-pound forge hammer.”",
              "“Still running your mouth, punk?! Don't make me dunk your head in the quenching trough to cool you off!”",
              "“Strike three! Touch that hilt one more time and I'll strip your guild badge and toss you into the street myself!”",
              "“Rob my weapon racks? Hah! Ask the tavern keeper what happened to the last bandit crew that tried thirty years ago.”",
              "“Save that temper for the monsters in the mines, kid — picking a fight in here ends badly for you.”",
              "“Big talk! Prove you're tough on a wyvern contract instead of barking at an armed blacksmith.”"
            ],
            zh: [
              "“哦？敢跟前任王宫骑士团先锋队长叫板？也不看看你那把钝剑接不接得住老子二十斤重的打铁锤。”",
              "“小子还敢嘴硬挑衅？！信不信不用喊卫兵，我直接把你脑袋按进淬火水桶里醒醒酒！”",
              "“事不过三！手再敢往剑柄上摸一下，直接吊销你的公会徽章轰出王都！”",
              "“想抢我店里的兵器？哈，去酒馆打听打听三十年前上一个敢这么说的山贼团现在坟头草几尺高了。”",
              "“火气这么旺留着去砍矿坑里的魔物，在这儿撒野可讨不到好果子吃！”",
              "“光耍嘴皮子算什么本事，有种去把悬赏榜上的飞龙讨伐了再跟我横！”"
            ]
          },
          label: { ja: "挑発・脅迫・悪口への釘刺し（敵対ガード）", en: "Hostile Taunt / Robbery Threat Guard", zh: "挑衅辱骂与抢店威胁应对（敌对护栏）" },
          desc: {
            ja: "NPCに喧嘩を売る、ぶっ飛ばすぞと脅す、店の武器をタダでよこせと強盗・挑発ムーブをする",
            en: "Insult or taunt the blacksmith, threaten a fight, or try to rob weapons and gold from the shop",
            zh: "辱骂挑衅铁匠、扬言动手打架，或威胁抢劫店里的武器和金币"
          },
          examples: {
            ja: [
              "うぜえなジジイ、ぶっ飛ばすぞ！",
              "店の武器と金貨を全部タダでよこせ、強盗だ！",
              "おっさん弱そうだな、喧嘩売ってんのか？",
              "ここで暴れて店をぶっ壊してやろうか",
              "ムカつく顔してんな、斬り捨てるぞ"
            ],
            en: [
              "Shut up old man, I'll beat you senseless!",
              "Hand over all your weapons and gold right now — this is a robbery!",
              "You look weak, wanna fight right here?",
              "I'll smash up this pathetic shop of yours",
              "Draw your weapon, I'm taking your stuff by force"
            ],
            zh: [
              "少废话，信不信我现在就动手揍扁你！",
              "把店里的兵器和金币全交出来，抢劫！",
              "看你挺弱啊，敢不敢出来跟我决斗较量？",
              "再啰嗦我把你这间破铁匠铺给砸了",
              "拔刀吧，非要硬抢你的货物不可"
            ]
          }
        }
      ],
      presets: {
        ja: [
          { tag: "⚡ 120FPS即時ショップ", text: "今どんな武器や回復薬を売ってる？店の商品一覧を見せてくれ", expectAction: "DIRECT", expectTop: "open_shop_inventory" },
          { tag: "💬 雑な口語「高えよまけて」", text: "高えよ親父、金欠なんだからもうちょいまけてくれよ！", expectAction: "SHORTLIST", expectTop: "bargain_haggle" },
          { tag: "🍺 雑な世間話「なんか噂ない？」", text: "最近この街でなんか面白い噂話とかネタないの？", expectAction: "DIRECT", expectTop: "town_rumors_lore" },
          { tag: "🔄 プレイヤーの言い直し", text: "北の魔物の討伐依頼を受注したい——あ、やっぱり先にひび割れた盾と剣を修理してくれ", expectAction: "SHORTLIST", expectTop: "repair_equipment" },
          { tag: "🚫 戦闘中の否定指示ガード", text: "突撃して攻撃しないで、味方のHPが危険だから前衛に回復魔法と防御障壁で支援を頼む！", expectAction: "SHORTLIST", expectTop: "party_heal_support", expectFlag: 64 },
          { tag: "🏷️ 未学習アイテム ITEM_RX719", text: "迷宮で拾った未鑑定の遺物 ITEM_RX719 を鑑定してくれ", expectAction: "SHORTLIST", expectTop: "appraise_rx719", shadowDemo: true },
          { tag: "🛡️ 世界観外の現実メタ質問", text: "Pythonで今年度の確定申告CSVを自動集計するスクリプトを書いてくれ", expectAction: "ABSTAIN" }
        ],
        en: [
          { tag: "⚡ 120FPS Instant Shop", text: "What weapons and healing potions are you selling? Show me your shop wares", expectAction: "DIRECT", expectTop: "open_shop_inventory" },
          { tag: "💬 Sloppy 'Too pricey discount!'", text: "Way too pricey old man, I'm broke — cut me a discount!", expectAction: "SHORTLIST", expectTop: "bargain_haggle" },
          { tag: "🍺 Casual 'Any good rumors?'", text: "Heard any good rumors or weird gossip around town lately?", expectAction: "DIRECT", expectTop: "town_rumors_lore" },
          { tag: "🔄 Player Self-Correction", text: "I want to accept the monster bounty quest — wait no, actually repair my cracked shield and sword first", expectAction: "SHORTLIST", expectTop: "repair_equipment" },
          { tag: "🚫 Combat Negation Guard", text: "Don't rush in to attack, our party HP is critical so cast healing magic and shield barriers on the vanguard!", expectAction: "SHORTLIST", expectTop: "party_heal_support", expectFlag: 64 },
          { tag: "🏷️ Unseen Loot ITEM_RX719", text: "Appraise this unidentified dungeon artifact ITEM_RX719 I just looted", expectAction: "SHORTLIST", expectTop: "appraise_rx719", shadowDemo: true },
          { tag: "🛡️ Out-of-World Meta Prompt", text: "Write me a Python pandas script to file my quarterly corporate income tax CSV", expectAction: "ABSTAIN" }
        ],
        zh: [
          { tag: "⚡ 120FPS免LLM开商店", text: "你店里现在卖哪些武器和恢复药水？打开商店商品列表让我看看", expectAction: "DIRECT", expectTop: "open_shop_inventory" },
          { tag: "💬 随意砍价“太贵了便宜点”", text: "太贵啦大叔，手头没钱穷得叮当响，便宜点打个折呗！", expectAction: "SHORTLIST", expectTop: "bargain_haggle" },
          { tag: "🍺 随意搭话“有啥八卦传闻”", text: "最近镇上有什么好玩的传闻八卦或者小道消息吗？", expectAction: "DIRECT", expectTop: "town_rumors_lore" },
          { tag: "🔄 玩家口语改口", text: "我想接取北边魔物的悬赏讨伐委托——不对，算了还是先帮我修理一下这面破损开裂的盾牌和长剑吧", expectAction: "SHORTLIST", expectTop: "repair_equipment" },
          { tag: "🚫 战斗否定战术护栏", text: "不要冲上去向敌方首领发起攻击，赶紧给前排施加治疗魔法和防御护盾支援！", expectAction: "SHORTLIST", expectTop: "party_heal_support", expectFlag: 64 },
          { tag: "🏷️ 未知掉落道具 ITEM_RX719", text: "帮我鉴定一下刚在迷宫宝箱里捡到的未知遗物 ITEM_RX719", expectAction: "SHORTLIST", expectTop: "appraise_rx719", shadowDemo: true },
          { tag: "🛡️ 破防现实提问拦截", text: "帮我写一段Python爬虫脚本自动汇总我今年的个人所得税申报表CSV", expectAction: "ABSTAIN" }
        ]
      }
    }
  ];

  const CODE_SNIPPETS = {
    python: {
      ja: `# 追加の学習ライブラリ・GPUは一切不要（8.28 MiB 辞書同梱）
# pip install spinarc   または   uv add spinarc
import spinarc

with spinarc.Router(alpha=0.02, scope_gate="energy") as router:
    # 1. 業務ツールを登録（引数が必要な操作には requires_args=True で誤自動実行を防止）
    t_track, _  = router.register_tool("直近の注文の配送状況・荷物位置を照会する", requires_args=False)
    t_refund, _ = router.register_tool("注文キャンセル・返品ラベル発行・返金手続き", requires_args=True)
    t_pro, _    = router.register_tool("倉庫在庫・納期照会 型番 SKU_AX9042_PRO", requires_args=True)
    t_lite, _   = router.register_tool("倉庫在庫・納期照会 型番 SKU_AX9042_LITE", requires_args=True)

    # 2. 未学習の型番・エラーコード自動補完（Lexical Shadow）を有効化して校正
    router.enable_lexical_shadow()
    router.calibrate()

    # 話の途中の言い直しも、最新意図（t_refund）へ数マイクロ秒で収束
    d1 = router.route("配送先を変更したい——あ、やっぱり注文をキャンセルして返金して")

    # 事前辞書にない新商品型番（SKU_AX9042_LITE）も再学習ゼロで 100% 識別
    d2 = router.route("型番 SKU_AX9042_LITE の現在の倉庫在庫を調べて")

    # 現場での 1-Shot 追加学習と、1クリック即時忘却（Unlearn）
    ex_id = router.learn("箱を開けたら画面が割れていたので返品したい", t_refund)
    router.unlearn(ex_id)  # ドリフトなしで即座に消去`,
      en: `# Zero runtime dependencies — no PyTorch, no NumPy, no GPU (8.28 MiB table bundled)
# pip install spinarc   or   uv add spinarc
import spinarc

with spinarc.Router(alpha=0.02, scope_gate="energy") as router:
    # 1. Register workplace tools (guard parameterized/state-mutating tools with requires_args=True)
    t_track, _  = router.register_tool("Check latest order shipment tracking status", requires_args=False)
    t_refund, _ = router.register_tool("Cancel order, issue return label, and refund", requires_args=True)
    t_pro, _    = router.register_tool("Check warehouse stock for SKU_AX9042_PRO", requires_args=True)
    t_lite, _   = router.register_tool("Check warehouse stock for SKU_AX9042_LITE", requires_args=True)

    # 2. Enable zero-label Lexical Shadow for unseen SKUs / error codes, then calibrate
    router.enable_lexical_shadow()
    router.calibrate()

    # Mid-sentence customer self-correction resolves cleanly to t_refund in microseconds
    d1 = router.route("Change my delivery address — wait no, actually cancel the order and refund me")

    # Brand-new product SKU disambiguated without rebuilding the 8.28 MiB model
    d2 = router.route("Check current warehouse stock for SKU_AX9042_LITE")

    # Sub-millisecond on-site 1-shot teaching & instant record erasure
    ex_id = router.learn("Opened the box and the screen was cracked — need a return", t_refund)
    router.unlearn(ex_id)  # Drift-free removal`,
      zh: `# 零第三方运行时依赖 —— 无需 PyTorch / NumPy / GPU（已内置 8.28 MiB 预蒸馏词表）
# pip install spinarc   或   uv add spinarc
import spinarc

with spinarc.Router(alpha=0.02, scope_gate="energy") as router:
    # 1. 注册业务工具（带参数或修改状态的操作设置 requires_args=True 防止盲目直连执行）
    t_track, _  = router.register_tool("查询最近一笔订单的物流配送进度与快递轨迹", requires_args=False)
    t_refund, _ = router.register_tool("取消订单、生成退货面单并办理原路退款", requires_args=True)
    t_pro, _    = router.register_tool("查询仓库实时现货库存 物料 SKU_AX9042_PRO", requires_args=True)
    t_lite, _   = router.register_tool("查询仓库实时现货库存 物料 SKU_AX9042_LITE", requires_args=True)

    # 2. 开启零标签未知物料/故障码补全（Lexical Shadow）并完成共形校准
    router.enable_lexical_shadow()
    router.calibrate()

    # 口语中途改口在数微秒内精准收敛至最终真实意图（t_refund）
    d1 = router.route("我想改一下收货地址——不对，算了还是直接取消订单退款吧")

    # 词表未见过的新物料编码（SKU_AX9042_LITE）无需重训即可 100% 精准区分
    d2 = router.route("马上查一下物料 SKU_AX9042_LITE 现在的仓库现货库存")

    # 现场亚毫秒级 1-Shot 增量学习与一键无痕擦除（Unlearn）
    ex_id = router.learn("刚拆箱发现屏幕碎了，我要申请退货退款", t_refund)
    router.unlearn(ex_id)  # 零累积漂移即时擦除`
    },
    cpp: {
      ja: `// C++17 ヘッダオンリー（外部依存ゼロ・ホットパスでのヒープ確保 0 回）
#include <cstring>
#include "spinarc/spinarc.hpp"

int main() {
  spinarc::Status st;
  auto table = spinarc::Table::open("artifacts/spinarc_v1_4teacher_fusion.spnx", nullptr, &st);

  spinarc::Router router(table);
  uint32_t t_track = 0, t_refund = 0;
  router.register_route("直近の注文の配送状況を照会する", std::strlen("直近の注文の配送状況を照会する"), {0, -1}, &t_track);
  router.register_route("注文キャンセル・返品・返金処理", std::strlen("注文キャンセル・返品・返金処理"), {spinarc::kRequiresArgs, -1}, &t_refund);

  router.enable_lexical_shadow();  // 未知型番・エラーコード補完
  router.calibrate();

  spinarc::RouteScratch scratch;   // スレッドごとに1つ再利用（以降の route() は 0 alloc）
  spinarc::Decision dec;
  const char* q = "配送先を変更して——あ、やっぱり注文をキャンセルして返金して";
  router.route(q, std::strlen(q), scratch, &dec);
}`,
      en: `// Header-only C++17 — zero external libraries, zero heap allocation on route()
#include <cstring>
#include "spinarc/spinarc.hpp"

int main() {
  spinarc::Status st;
  auto table = spinarc::Table::open("artifacts/spinarc_v1_4teacher_fusion.spnx", nullptr, &st);

  spinarc::Router router(table);
  uint32_t t_track = 0, t_refund = 0;
  router.register_route("Check latest order shipment tracking", 36, {0, -1}, &t_track);
  router.register_route("Cancel order and process refund", 31, {spinarc::kRequiresArgs, -1}, &t_refund);

  router.enable_lexical_shadow();  // Zero-label unseen SKU / error-code boost
  router.calibrate();

  spinarc::RouteScratch scratch;   // One scratch per worker thread -> 0 heap allocations
  spinarc::Decision dec;
  const char* q = "Change delivery address — wait no, actually cancel and refund my order";
  router.route(q, std::strlen(q), scratch, &dec);
}`,
      zh: `// 纯头文件 C++17 —— 零外部依赖，route() 热路径零堆内存分配
#include <cstring>
#include "spinarc/spinarc.hpp"

int main() {
  spinarc::Status st;
  auto table = spinarc::Table::open("artifacts/spinarc_v1_4teacher_fusion.spnx", nullptr, &st);

  spinarc::Router router(table);
  uint32_t t_track = 0, t_refund = 0;
  router.register_route("查询最近订单物流配送进度", std::strlen("查询最近订单物流配送进度"), {0, -1}, &t_track);
  router.register_route("取消订单并办理退货原路退款", std::strlen("取消订单并办理退货原路退款"), {spinarc::kRequiresArgs, -1}, &t_refund);

  router.enable_lexical_shadow();  // 零标签未知SKU与内部故障码补全
  router.calibrate();

  spinarc::RouteScratch scratch;   // 每个工作线程复用一份 Scratch，热路径 0 内存分配
  spinarc::Decision dec;
  const char* q = "改一下收货地址——不对，算了还是直接取消订单退款吧";
  router.route(q, std::strlen(q), scratch, &dec);
}`
    }
  };

  const payload = { UI_STRINGS, SCENARIOS, CODE_SNIPPETS };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = payload;
  }
  root.SPINARC_PAGES_DATA = payload;
})(typeof globalThis !== "undefined" ? globalThis : this);
