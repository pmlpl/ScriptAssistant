// 工作台全局状态（pinia）：当前项目 / 分镜表 / 角色 / ComfyUI 在线状态 / 批量出图 job。
// 六步创作的状态驱动核心：project.status 决定各栏可用动作。
import { acceptHMRUpdate, defineStore } from 'pinia'
import { api, openSSE } from '../api/client'

export const STATUS_LABEL = {
  draft: '草稿',
  expanding: '扩写中',
  storyboarding: '已拆分',
  imaging: '出图中',
  exported: '已导出',
}

/** 剧本气泡下方的小字（实时态与回放同一规则）：v4 · 3041 字（基于 v3 修订） */
export function scriptMetaLine(meta) {
  if (!meta || meta.version == null) return ''
  return `剧本 v${meta.version} 落库${meta.mode === 'revise' && meta.base_version != null ? `（基于 v${meta.base_version}）` : ''} · ${meta.length} 字`
}

/** 服务端消息行 → 聊天气泡。 */
function fromServer(m) {
  const text = m.text || ''
  // 剧本全文右侧就能看：回放时同样折叠，避免刷新后对话框被几千字撑满
  const folded = text.length > 400 ? text : ''
  return {
    role: m.role,
    text: folded ? '' : text,
    folded,
    kind: m.kind || '',
    meta: scriptMetaLine(m.meta),
    topic: m.meta?.topic || '',
    label: m.meta?.label || '',
    idea: m.meta?.idea || '',
    usage: m.meta?.usage || null,
    at: m.created_at ? new Date(m.created_at).getTime() : Date.now(),
  }
}

export const useWorkbench = defineStore('workbench', {
  state: () => ({
    projectId: null,
    project: null, // {id, name, idea, style_config, status}
    script: null, // {version, content, created_at} 当前查看的剧本全文
    scriptVersions: [], // [{version, length, created_at}] 倒序（对比选择器）
    storyboard: null, // {scene_count, shot_count, scenes: [...]}
    characters: [],
    comfy: null, // /comfy/health 响应
    comfyPolling: null, // 定时器句柄
    preview: null, // 灯箱预览的资产（AssetOut）
    overlay: null, // 遮罩弹层：null | 'settings' | 'forge'
    lastUsage: null, // 最近一次流式 usage（上下文占用/缓存命中）
    cacheSamples: [], // 每次流式的命中率样本 → 平均缓存命中率
    llmSettings: null, // 全局模型配置（GET /settings/llm；不含明文 Key）

    // 对话/流程态（chat 为内存实时态；P4.3 起定型消息由后端落 chat_messages，loadChat 回放）
    chat: [], // {role: 'user'|'assistant'|'system', text, kind, meta?, topic?, label?}
    expanding: false,
    chatting: false, // P4.6：对话问答流式中
    splitRunning: false,
    clarifyRunning: false,
    extractRunning: false,
    clarifyPending: null, // {topic, label, question, resolve}
    confirmPending: null, // {intent: 'expand'|'revise', idea} 高成本动作待确认
    choicePending: null, // {idea} 规则判不准，等用户选「新扩写 / 修订上一版」
    installPending: null, // P7：助手提出的安装方案 {proposal_id, kind, name, url, reason, folder, size_bytes}
    installQueue: [], // 同一轮里的后续方案排队，逐个确认（节点包 + 多个权重模型）
    installBusy: false,
    flowPending: null, // P13.3：助手发起的流程提案 {proposal_id, kind: expand|extract|split, revise, idea, reason}
    flowBusy: false,
    flowJob: null, // 用户确认后进行中的流程任务（轮询进度）
    flowTimer: null,
    streamText: '',

    // 批量出图
    batchJob: null,
    batchTimer: null,

    error: null, // 顶层错误条
  }),

  getters: {
    statusLabel: (s) => STATUS_LABEL[s.project?.status] || s.project?.status || '',
    comfyOnline: (s) => !!s.comfy?.online,
    scenes: (s) => s.storyboard?.scenes || [],
    shotTotal: (s) => s.storyboard?.shot_count || 0,
    generatedCount: (s) => {
      let n = 0
      for (const sc of s.storyboard?.scenes || [])
        for (const sh of sc.shots) if (sh.status === 'generated') n += 1
      return n
    },
    // 平均缓存命中率（0-100）；无样本返回 null
    avgCacheRate(s) {
      if (!s.cacheSamples.length) return null
      const avg = s.cacheSamples.reduce((a, b) => a + b, 0) / s.cacheSamples.length
      return Math.round(avg * 100)
    },
    // 上下文窗口（tokens）：设置页可改，默认 1M（deepseek-flash）
    contextWindow: (s) => s.llmSettings?.context_window || 1000000,
    contextWindowLabel() {
      const n = this.contextWindow
      return n >= 1000000 ? `${+(n / 1000000).toFixed(1)}M` : `${Math.round(n / 1000)}K`
    },
    // 最近一次调用的 prompt tokens（展开/对话都算）
    contextTokensLabel(s) {
      const n = s.lastUsage?.prompt_tokens || 0
      if (!n) return ''
      if (n >= 1000000) return `${+(n / 1000000).toFixed(1)}M`
      return n >= 1000 ? `${+(n / 1000).toFixed(1)}K` : `${n}`
    },
    // 最近一次缓存命中率（0-100）；无缓存字段返回 null
    lastCacheRate(s) {
      const u = s.lastUsage
      const denom = (u?.cache_hit_tokens || 0) + (u?.cache_miss_tokens || 0)
      return denom > 0 ? Math.round(((u.cache_hit_tokens || 0) / denom) * 100) : null
    },
    // 上下文占用率（0-1）：prompt_tokens / 当前模型窗口
    contextRatio(s) {
      if (!s.lastUsage?.prompt_tokens) return null
      return Math.min(s.lastUsage.prompt_tokens / this.contextWindow, 1)
    },
    busy() {
      return this.expanding || this.chatting || this.splitRunning || this.clarifyRunning || this.extractRunning
    },
  },

  actions: {
    say(role, text, kind = '') {
      this.chat.push({ role, text, kind, at: Date.now() })
    },

    /** 前端本地消息（闲聊 / 待确认 / 客户端错误）：实时进内存 + 尽力补录到 chat_messages。 */
    sayLocal(role, text, kind = '', meta = null) {
      this.say(role, text, kind)
      if (!this.projectId) return
      api.postChatMessage(this.projectId, { role, kind, text, meta }).catch(() => {})
    },

    /** 回放服务端对话（刷新/重启后可见）；末条若是待回答的澄清提问则恢复问答态。 */
    async loadChat() {
      this.chat = []
      this.clarifyPending = null
      this.confirmPending = null
      this.choicePending = null
      this.installPending = null
      this.installQueue = []
      this.flowPending = null
      try {
        const rows = (await api.chatMessages(this.projectId)).messages
        this.chat = rows.map(fromServer)
      } catch {
        return
      }
      // 上下文圆环 / 命中率：从历史 expand 消息的 usage 恢复
      const usages = this.chat.map((m) => m.usage).filter(Boolean)
      this.cacheSamples = usages
        .map((u) => {
          const denom = (u.cache_hit_tokens || 0) + (u.cache_miss_tokens || 0)
          return denom > 0 ? (u.cache_hit_tokens || 0) / denom : null
        })
        .filter((v) => v != null)
      this.lastUsage = usages.at(-1) || null
      const last = this.chat[this.chat.length - 1]
      if (last?.role === 'assistant' && last.kind === 'ask' && last.topic) {
        if (last.topic.startsWith('confirm:')) {
          this.confirmPending = { intent: last.topic.slice(8), idea: last.idea }
        } else if (last.topic === 'choice') {
          this.choicePending = { idea: last.idea }
        } else {
          this.clarifyPending = { topic: last.topic, label: last.label, question: last.text, resolve: null }
        }
      }
    },

    async loadProject(id) {
      this.projectId = id
      const list = await api.listProjects()
      this.project = list.find((p) => p.id === Number(id)) || null
      await Promise.all([
        this.refreshStoryboard(),
        this.refreshCharacters(),
        this.refreshComfy(),
        this.loadScript(),
        this.loadScriptVersions(),
        this.loadChat(),
      ])
      this.startComfyPolling()
      // 刷新页面恢复：仍在跑的批量出图任务继续轮询
      try {
        const jobs = await api.batchJobs(id)
        const running = jobs.find((j) => ['pending', 'running'].includes(j.status))
        if (running) {
          this.batchJob = running
          this.pollBatch()
        }
      } catch { /* 列表端点不可用则跳过 */ }
    },

    async loadScript(version = null) {
      if (!this.projectId) return
      try {
        this.script = await api.script(this.projectId, version)
      } catch {
        this.script = null
      }
    },

    async loadScriptVersions() {
      if (!this.projectId) return
      try {
        this.scriptVersions = (await api.scripts(this.projectId)).versions
      } catch {
        this.scriptVersions = []
      }
    },

    /** 取指定版本全文（剧本对比视图用），不写当前查看状态。 */
    apiScript(version) {
      return api.script(this.projectId, version)
    },

    openPreview(asset) {
      if (asset) this.preview = asset
    },
    closePreview() {
      this.preview = null
    },

    async refreshStoryboard() {
      if (!this.projectId) return
      try {
        this.storyboard = await api.storyboard(this.projectId)
      } catch (e) {
        this.storyboard = null
      }
    },

    async refreshCharacters() {
      if (!this.projectId) return
      try {
        this.characters = (await api.listCharacters(this.projectId)).characters
      } catch {
        this.characters = []
      }
    },

    async refreshComfy() {
      try {
        this.comfy = await api.comfyHealth()
      } catch {
        this.comfy = { online: false }
      }
    },

    startComfyPolling() {
      if (this.comfyPolling) return
      this.comfyPolling = setInterval(() => this.refreshComfy(), 5000)
    },

    stopAll() {
      if (this.comfyPolling) clearInterval(this.comfyPolling)
      if (this.batchTimer) clearInterval(this.batchTimer)
      this.comfyPolling = this.batchTimer = null
    },

    // ---- 第 2 步：expand（SSE 流式）----
    // ---- 第 2 步：expand（SSE 流式）。revise=true 为「在上一版基础上修订」；
    //      silentUser=true 表示用户原话气泡已在「待确认」前显示过，不再重复 ----
    async expand(ideaText, { revise = false, silentUser = false } = {}) {
      if (this.expanding) return
      this.expanding = true
      this.streamText = ''
      if (!silentUser) this.say('user', ideaText)
      this.say('assistant', '', 'stream')
      const idx = this.chat.length - 1
      let acc = '' // 流式累计全文；气泡只显示尾部，避免几千字刷屏
      try {
        await openSSE(
          `/api/projects/${this.projectId}/expand`,
          { idea: ideaText, use_reference: revise },
          (ev) => {
          if (ev.event === 'token') {
            acc += ev.data
            this.chat[idx].text = acc.length > 300 ? `…${acc.slice(-300)}` : acc
          } else if (ev.event === 'progress') {
            const p = ev.data
            this.chat[idx].kind = p.phase === 'retry' ? 'warn' : 'progress'
            this.chat[idx].meta = p.message || (p.phase === 'streaming' ? `首 token ${p.first_token_sec}s` : '')
          } else if (ev.event === 'done') {
            this.chat[idx].kind = 'done'
            this.chat[idx].meta = scriptMetaLine({ ...ev.data, mode: revise ? 'revise' : 'expand' })
            // 剧本全文在右栏可见，对话框只留一行摘要（超长才折叠，闲聊不受影响）
            const full = acc || this.chat[idx].text
            if (full.length > 400) {
              this.chat[idx].folded = full
              this.chat[idx].text = ''
            } else {
              this.chat[idx].text = full
            }
            this.chat[idx].usage = ev.data.usage || null
            const u = ev.data.usage
            if (u) {
              this.lastUsage = u
              const denom = (u.cache_hit_tokens || 0) + (u.cache_miss_tokens || 0)
              if (denom > 0) this.cacheSamples.push((u.cache_hit_tokens || 0) / denom)
            }
          } else if (ev.event === 'error') {
            // P4.3：模型最终失败服务端发 error 事件（并已记入对话日志）
            this.chat[idx].kind = 'error'
            this.chat[idx].meta = ev.data.detail
          }
        })
        await this.refreshStoryboard()
        await this.loadScript()
        await this.loadScriptVersions()
        await this.loadProjectSilently()
      } catch (e) {
        this.chat[idx].kind = 'error'
        this.chat[idx].meta = e.message
        this.sayLocal('system', `扩写失败：${e.message}`, 'error') // 服务端未发出 error 事件（网络/非 2xx）才走到这里
      } finally {
        this.expanding = false
      }
    },

    // ---- 第 3 步：split（SSE 进度）----
    async split() {
      if (this.splitRunning) return
      this.splitRunning = true
      this.say('system', '正在拆分场景与分镜…', 'progress')
      const idx = this.chat.length - 1
      try {
        await openSSE(`/api/projects/${this.projectId}/split`, {}, (ev) => {
          if (ev.event === 'progress') {
            this.chat[idx].text = ev.data.message || '拆分中…'
          } else if (ev.event === 'done') {
            this.chat[idx].kind = 'done'
            this.chat[idx].text = ev.data.text || this.chat[idx].text // 服务端文案（与回放一致）
          } else if (ev.event === 'error') {
            this.chat[idx].kind = 'error'
            this.chat[idx].text = ev.data.detail
          }
        })
      } catch (e) {
        this.chat[idx].kind = 'error'
        this.chat[idx].text = e.message
        this.sayLocal('system', `拆分失败：${e.message}`, 'error')
      } finally {
        this.splitRunning = false
        await this.refreshStoryboard()
        await this.loadProjectSilently()
      }
    },

    // ---- 第 4 步：角色提取 + clarify 问答 ----
    async extract() {
      if (this.extractRunning) return
      this.extractRunning = true
      try {
        const r = await api.extractCharacters(this.projectId)
        this.say('system', `已提取 ${r.characters.length} 个角色，开始逐个澄清`, 'done')
        await this.refreshCharacters()
        for (const c of r.characters) await this.clarifyLoop(`character:${c.id}`, c.name)
      } catch (e) {
        this.sayLocal('system', `角色提取失败：${e.message}`, 'error')
      } finally {
        this.extractRunning = false
      }
    },

    /** 单个 topic 的 clarify 回路：question → 用户答 → done。resolve 后返回 done 数据。 */
    clarifyLoop(topic, label) {
      return new Promise((resolve) => {
        this.clarifyPending = { topic, label, question: null, resolve }
        this._clarifyStart()
      })
    },

    async _clarifyStart(answer) {
      const pend = this.clarifyPending
      if (!pend || this.clarifyRunning) return
      this.clarifyRunning = true
      const { topic, label } = pend
      // 先补进度气泡再取下标：否则 question 会覆盖上一条消息（首次提问时的 off-by-one）
      if (!answer) this.say('assistant', `澄清 · ${label}`, 'progress')
      const idx = this.chat.length - 1
      try {
        await openSSE(
          `/api/projects/${this.projectId}/clarify`,
          { topic, answer },
          (ev) => {
            if (ev.event === 'progress') {
              this.chat[idx].meta = ev.data.message
            } else if (ev.event === 'question') {
              pend.label = ev.data.label || pend.label
              pend.question = ev.data.question
              this.chat[idx].kind = 'ask'
              this.chat[idx].text = ev.data.question
              this.chat[idx].meta = ''
            } else if (ev.event === 'done') {
              this.chat[idx].kind = 'done'
              this.chat[idx].text = ev.data.text || pend.label || ''
              this.chat[idx].meta = ''
            } else if (ev.event === 'error') {
              this.chat[idx].kind = 'error'
              this.chat[idx].text = ev.data.detail
            }
          },
        )
      } catch (e) {
        this.chat[idx].kind = 'error'
        this.chat[idx].text = e.message
        this.sayLocal('system', `澄清失败：${e.message}`, 'error')
      } finally {
        this.clarifyRunning = false
        if (pend.question) {
          // 等用户在输入框回答；answerClarify 由 ChatPane 调用
        } else {
          const resolve = pend.resolve
          this.clarifyPending = null
          await this.refreshCharacters()
          if (topic.startsWith('shot:')) await this.refreshStoryboard() // 画面澄清覆盖了英文 tag
          resolve?.(true)
        }
      }
    },

    /** 用户回答当前 clarify 问题，继续回路。 */
    async answerClarify(text) {
      const pend = this.clarifyPending
      if (!pend || !text.trim()) return
      this.say('user', text)
      this.say('assistant', `澄清 · ${pend.label}`, 'progress')
      const q = pend.question
      pend.question = null
      await this._clarifyStart(text)
    },

    // ---- 第 5 步：出图 ----
    async generateCharacterImage(cid, seed) {
      return api.generateCharacter(cid, seed ? { seed } : {})
    },
    async generateShotImage(sid, body = {}) {
      return api.generateShot(sid, body)
    },

    async startBatch(scope, sceneId = null, force = false) {
      try {
        this.batchJob = await api.batchGenerate(this.projectId, { scope, scene_id: sceneId, force })
        this.say('system', `批量出图已启动（${scope === 'project' ? '整项目' : '整场景'}）`, 'progress')
        this.pollBatch()
      } catch (e) {
        this.sayLocal('system', `批量出图启动失败：${e.message}`, 'error')
      }
    },

    pollBatch() {
      if (this.batchTimer) clearInterval(this.batchTimer)
      this.batchTimer = setInterval(async () => {
        if (!this.batchJob) return clearInterval(this.batchTimer)
        try {
          this.batchJob = await api.batchJob(this.projectId, this.batchJob.id)
          if (['done', 'error'].includes(this.batchJob.status)) {
            clearInterval(this.batchTimer)
            this.batchTimer = null
            const p = this.batchJob.progress
            const bits = [`出图 ${p.generated}/${p.total}`]
            if (p.skipped) bits.push(`跳过 ${p.skipped}`)
            if (this.batchJob.blocked.length) bits.push(`无英文tag ${this.batchJob.blocked.length}`)
            if (this.batchJob.errors.length) bits.push(`失败 ${this.batchJob.errors.length}`)
            // 服务端 summary 与 chat_messages 落的是同一字符串；旧后端无 summary 时本地拼
            const text =
              this.batchJob.summary ||
              `批量出图${this.batchJob.status === 'done' ? '结束' : '终止'}：${bits.join(' · ')}`
            this.say('system', text, this.batchJob.status === 'done' ? 'done' : 'error')
            await this.refreshStoryboard()
            await this.loadProjectSilently()
          }
        } catch {
          clearInterval(this.batchTimer)
          this.batchTimer = null
        }
      }, 1000)
    },

    async loadProjectSilently() {
      const list = await api.listProjects()
      this.project = list.find((p) => p.id === Number(this.projectId)) || this.project
    },

    // ---- 意图路由（后端纯规则，零 LLM）：宁可多问一句，不错跑一次 3-4 分钟的扩写 ----
    async cancelPending() {
      this.confirmPending = null
      this.choicePending = null
      this.sayLocal('user', '取消')
    },

    /** 「开始」按钮：按待确认的意图执行（用户原话已显示过，不重复）。 */
    async runConfirm(quiet = false) {
      const p = this.confirmPending
      if (!p) return
      this.confirmPending = null
      if (!quiet) this.sayLocal('user', '开始')
      if (p.intent === 'extract') return this.extract()
      await this.expand(p.idea, { revise: p.intent === 'revise', silentUser: true })
    },

    /** 「选一个」按钮：新扩写 / 修订上一版。 */
    async runChoice(revise, quiet = false) {
      const p = this.choicePending
      if (!p) return
      this.choicePending = null
      if (!quiet) this.sayLocal('user', revise ? '修订上一版' : '新扩写')
      await this.expand(p.idea, { revise, silentUser: true })
    },

    /** P4.6 对话问答：真实模型流式回答（带当前剧本 + 最近对话），不产出剧本。 */
    async chatReply(text) {
      if (this.chatting) return
      this.chatting = true
      this.say('user', text)
      this.say('assistant', '', 'stream')
      const idx = this.chat.length - 1
      try {
        await openSSE(`/api/projects/${this.projectId}/chat`, { text }, (ev) => {
          if (ev.event === 'token') {
            this.chat[idx].text += ev.data
          } else if (ev.event === 'progress') {
            this.chat[idx].meta = ev.data.message || ''
          } else if (ev.event === 'image') {
            // P5.3：出图类工具把成图直接推进对话，点开看原图
            if (ev.data?.url) {
              if (!this.chat[idx].images) this.chat[idx].images = []
              this.chat[idx].images.push({ url: ev.data.url, label: ev.data.label || '成图' })
            }
          } else if (ev.event === 'confirm') {
            // 确认卡：流程动作（expand/extract/split，P13.3）与安装方案（P7）共用 confirm 事件，
            // 按 kind 分流；同轮多个方案排队，避免后来的覆盖前一个（确认卡只有一张）
            if (['expand', 'extract', 'split'].includes(ev.data?.kind)) {
              this.flowPending = ev.data
            } else if (this.installPending) {
              this.installQueue.push(ev.data)
            } else {
              this.installPending = ev.data
            }
          } else if (ev.event === 'done') {
            this.chat[idx].kind = 'done'
            this.chat[idx].meta = ''
            if (!this.chat[idx].text && ev.data?.text) this.chat[idx].text = ev.data.text
            // 对话也计入上下文/命中率（此前只有 expand 上报，圆环一直不动）
            const u = ev.data.usage
            this.chat[idx].usage = u || null
            if (u) {
              this.lastUsage = u
              const denom = (u.cache_hit_tokens || 0) + (u.cache_miss_tokens || 0)
              if (denom > 0) this.cacheSamples.push((u.cache_hit_tokens || 0) / denom)
            }
          } else if (ev.event === 'error') {
            this.chat[idx].kind = 'error'
            this.chat[idx].meta = ev.data.detail
          }
        })
      } catch (e) {
        this.chat[idx].kind = 'error'
        this.chat[idx].meta = e.message
        this.sayLocal('system', `回答失败：${e.message}`, 'error')
      } finally {
        this.chatting = false
      }
    },

    /** P7：用户同意安装 → 后端签发 token 并直接执行（不再绕一圈让模型转述）。 */
    async approveInstall() {
      const p = this.installPending
      if (!p || this.installBusy) return
      this.installBusy = true
      try {
        const r = await api.installApprove(p.proposal_id)
        this.installPending = this.installQueue.shift() || null
        const job = r.job
        this.sayLocal('system', `已开始安装：${p.name}${job?.id ? `（任务 ${job.id}）` : ''}`, 'done')
        this.watchInstallJob(job, p)
      } catch (e) {
        this.sayLocal('system', `确认失败：${e.message}`, 'error')
      } finally {
        this.installBusy = false
      }
    },

    /** 轮询安装任务：完成/失败都写进对话，用户不用去翻终端。 */
    async watchInstallJob(job, p) {
      if (!job?.id) return
      for (let i = 0; i < 180; i++) {
        await new Promise((r) => setTimeout(r, 5000)) // 最长约 15 分钟
        let j
        try {
          j = await api.installJob(job.id)
        } catch {
          return
        }
        if (j.status === 'done') {
          const tail = p.kind === 'node_pack' ? '，重启 ComfyUI 后生效' : ''
          this.sayLocal('system', `${p.name} 已装好${tail}`, 'done')
          return
        }
        if (j.status === 'error') {
          this.sayLocal('system', `${p.name} 安装失败：${j.message || j.phase || '未知原因'}`, 'error')
          return
        }
      }
    },

    rejectInstall() {
      const p = this.installPending
      if (!p) return
      api.installReject(p.proposal_id).catch(() => {})
      this.installPending = this.installQueue.shift() || null
      this.sayLocal('user', `先不装：${p.name}`)
    },

    // ---- P13.3 流程动作确认：助手发起的扩写/提取/拆分提案，用户点「开始」才执行 ----

    _flowTitle(p) {
      if (p.kind === 'extract') return '将提取角色并逐个澄清 · 约 1-2 分钟'
      if (p.kind === 'split') return '将拆分场景与镜头（覆盖现有分镜） · 约 2-3 分钟'
      return p.revise ? '将在上一版基础上修订剧本 · 约 3-4 分钟' : '将扩写新剧本 · 约 3-4 分钟'
    },

    async approveFlow(quiet = false) {
      const p = this.flowPending
      if (!p || this.flowBusy) return
      this.flowBusy = true
      if (!quiet) this.sayLocal('user', '开始')
      try {
        const job = await api.flowApprove(this.projectId, p.proposal_id)
        this.flowPending = null
        this.flowJob = job
        this.sayLocal('system', `${this._flowTitle(p)}——已开始`, 'progress')
        this.pollFlow()
      } catch (e) {
        this.sayLocal('system', `启动失败：${e.message}`, 'error')
      } finally {
        this.flowBusy = false
      }
    },

    cancelFlow() {
      const p = this.flowPending
      if (!p) return
      api.flowReject(this.projectId, p.proposal_id).catch(() => {})
      this.flowPending = null
      this.sayLocal('user', '取消')
    },

    pollFlow() {
      if (this.flowTimer) clearInterval(this.flowTimer)
      this.flowTimer = setInterval(async () => {
        if (!this.flowJob) return clearInterval(this.flowTimer)
        try {
          this.flowJob = await api.flowJob(this.projectId, this.flowJob.id)
        } catch {
          return
        }
        const j = this.flowJob
        if (j.status === 'done') {
          clearInterval(this.flowTimer)
          this.flowTimer = null
          await this._flowDone(j)
        } else if (j.status === 'error') {
          clearInterval(this.flowTimer)
          this.flowTimer = null
          this.sayLocal('system', `${this._flowTitle(j)}失败：${j.error || '未知原因'}`, 'error')
          this.flowJob = null
        }
      }, 1500)
    },

    async _flowDone(j) {
      this.flowJob = null
      if (j.kind === 'expand') {
        const v = j.result?.version
        this.say('system', v ? `剧本 v${v} 已生成（${j.result.length} 字），已写入项目` : '剧本已生成', 'done')
        await Promise.all([this.loadScript(), this.loadScriptVersions()])
        await this.loadProjectSilently()
      } else if (j.kind === 'extract') {
        const chars = j.result?.characters || []
        this.say('system', `已提取 ${chars.length} 个角色，开始逐个澄清`, 'done')
        await this.refreshCharacters()
        for (const c of chars) await this.clarifyLoop(`character:${c.id}`, c.name)
      } else if (j.kind === 'split') {
        this.say('system', j.result?.text || '拆分完成', 'done')
        await this.refreshStoryboard()
        await this.loadProjectSilently()
      }
    },

    /** 发送入口（C 方案）：澄清回答 → 待确认应答 → 全部交给对话模型（意图由模型 + 工具决定）。 */
    async dispatch(text) {
      const t = text.trim()
      if (!t) return
      if (this.clarifyPending?.question) {
        await this.answerClarify(t) // answerClarify 内部记录用户消息
        return
      }
      if (this.confirmPending || this.choicePending || this.flowPending) {
        const r = await api.intent(this.projectId, t).catch(() => null)
        if (r?.is_cancel) {
          if (this.flowPending) return this.cancelFlow()
          return this.cancelPending()
        }
        if (r?.is_confirm) {
          // 「选一个」里按确认 = 保守取新扩写；「待确认」按原意图；流程提案直接启动
          this.sayLocal('user', t)
          if (this.flowPending) return this.approveFlow(true)
          return this.confirmPending ? this.runConfirm(true) : this.runChoice(false, true)
        }
        // 不是确认/取消：当作新输入重新进对话
        this.confirmPending = this.choicePending = this.flowPending = null
      }
      if (this.chatting || this.expanding) return

      if (this.llmSettings && this.llmSettings.api_key_set === false) {
        this.sayLocal('user', t)
        this.sayLocal('assistant', '还没有配置对话模型：打开「设置 → 模型」，填好接口地址、模型和 API Key 后再问一次。')
        return
      }
      return this.chatReply(t)
    },

    /** 设置页保存：PATCH /projects 后同步本地 project。 */
    async saveProject(patch) {
      this.project = await api.patchProject(this.projectId, patch)
      return this.project
    },

    /** 全局模型配置：读取 / 保存（保存后后端即时重建 LLM 客户端）。 */
    async loadLLMSettings() {
      try {
        this.llmSettings = await api.llmSettings()
      } catch {
        this.llmSettings = null
      }
    },

    async saveLLMSettings(patch) {
      this.llmSettings = await api.saveLLMSettings(patch)
      return this.llmSettings
    },
  },
})

// pinia HMR：store 文件热更新时替换已创建的实例定义，
// 否则浏览器保留旧 store（新增 action 会报 "not a function"，本次已踩）
if (import.meta.hot) {
  import.meta.hot.accept(acceptHMRUpdate(useWorkbench, import.meta.hot))
}
