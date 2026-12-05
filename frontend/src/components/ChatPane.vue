<script setup>
// 左栏：对话创作——灵感输入/expand 流式/clarify 问答面板/批量出图进度
import { computed, nextTick, ref, watch } from 'vue'
import MarkdownIt from 'markdown-it'
import { useWorkbench } from '../stores/workbench'

const wb = useWorkbench()
// 气泡里的回答是 markdown（标题/列表/表格/加粗），之前用纯文本插值全裸露成符号
const md = new MarkdownIt({ html: false, linkify: true, breaks: true })
const renderMd = (t) => md.render(t || '')
const input = ref('')
const logEl = ref(null)
const stick = ref(true) // 用户在底部附近时自动跟随；上滚阅读时暂停

const lastText = computed(() => wb.chat[wb.chat.length - 1]?.text || '')

function onLogScroll() {
  const el = logEl.value
  if (!el) return
  stick.value = el.scrollHeight - el.scrollTop - el.clientHeight < 60
}

async function scrollToBottom() {
  await nextTick()
  const el = logEl.value
  if (el && stick.value) el.scrollTop = el.scrollHeight
}

// 消息条数变化 + 流式 token 增长都触发；用户上滚后不强行拽回
watch([() => wb.chat.length, lastText], () => scrollToBottom())
watch(
  [() => wb.clarifyPending?.question, () => wb.confirmPending, () => wb.choicePending, () => wb.installPending, () => wb.installQueue.length, () => wb.flowPending],
  () => scrollToBottom()
)

async function send() {
  const text = input.value.trim()
  if (!text) return
  input.value = ''
  stick.value = true // 自己发言一定回到底部
  await wb.dispatch(text)
}

function clarifyAnswerQuick(text) {
  input.value = text
  send()
}
</script>

<template>
  <section class="pane card">
    <div class="row spread head">
      <h3 class="pane-title">对话创作</h3>
      <span class="row metrics">
        <svg class="ring" viewBox="0 0 20 20" :title="wb.lastUsage?.prompt_tokens ? `上下文 ${wb.lastUsage.prompt_tokens} tok / ${wb.contextWindowLabel}` : '尚无模型调用'">
          <circle cx="10" cy="10" r="8" fill="none" stroke="var(--border)" stroke-width="2.5" />
          <circle
            v-if="wb.contextRatio != null"
            cx="10" cy="10" r="8" fill="none"
            stroke="var(--blue)" stroke-width="2.5" stroke-linecap="round"
            :stroke-dasharray="`${(wb.contextRatio * 50.3).toFixed(1)} 50.3`"
            transform="rotate(-90 10 10)"
          />
        </svg>
        <span v-if="wb.contextTokensLabel" class="hint" title="最近一次模型调用的 prompt tokens">
          {{ wb.contextTokensLabel }} tok
        </span>
        <span
          v-if="wb.lastCacheRate != null || wb.avgCacheRate != null"
          class="hint"
          :title="`最近一次缓存命中；平均 ${wb.avgCacheRate ?? '—'}%（${wb.cacheSamples.length} 次）`"
        >
          最近命中 {{ wb.lastCacheRate ?? wb.avgCacheRate }}%
        </span>
      </span>
    </div>

    <div ref="logEl" class="log" @scroll="onLogScroll">
      <div v-for="(m, i) in wb.chat" :key="i" class="msg" :class="m.role">
        <div v-if="m.folded" class="bubble done folded">
          <template v-if="m.expanded">
            <div class="md" v-html="renderMd(m.folded)" />
            <button type="button" class="more" @click="m.expanded = false">收起</button>
          </template>
          <template v-else>
            <span class="hint">{{ m.meta }}</span>
            <button type="button" class="more" @click="m.expanded = true">查看全文</button>
          </template>
        </div>
        <div v-else-if="m.text" class="bubble" :class="m.kind">
          <div v-if="m.role === 'assistant' && m.kind !== 'stream'" class="md" v-html="renderMd(m.text)" />
          <template v-else>{{ m.text }}</template>
          <span v-if="m.meta" class="hint meta">{{ m.meta }}</span>
        </div>
        <div v-else-if="m.meta" class="bubble progress-only">
          <span class="spin" /><span class="hint">{{ m.meta }}</span>
        </div>
        <div v-if="m.images?.length" class="shots">
          <a
            v-for="(img, j) in m.images"
            :key="j"
            class="shot"
            :href="img.url"
            target="_blank"
            :title="`${img.label} · 点击看原图`"
          >
            <img :src="img.url" :alt="img.label" loading="lazy" />
            <span class="hint">{{ img.label }}</span>
          </a>
        </div>
      </div>

      <div v-if="wb.installPending" class="card ask-box install-box">
        <p class="hint">
          助手想装点东西，需要你确认：
          <template v-if="wb.installQueue.length">后面还有 {{ wb.installQueue.length }} 个</template>
        </p>
        <p class="ask-q">{{ wb.installPending.name }}</p>
        <p class="hint">
          {{ wb.installPending.kind === 'node_pack' ? '节点包' : '模型' }}
          <template v-if="wb.installPending.size_bytes"> · {{ (wb.installPending.size_bytes / 1048576).toFixed(1) }} MB</template>
          · {{ wb.installPending.url }}
        </p>
        <p v-if="wb.installPending.reason" class="hint">{{ wb.installPending.reason }}</p>
        <div class="row ask-actions">
          <button class="primary" :disabled="wb.installBusy" @click="wb.approveInstall()">
            {{ wb.installBusy ? '确认中…' : '同意' }}
          </button>
          <button :disabled="wb.installBusy" @click="wb.rejectInstall()">取消</button>
        </div>
      </div>

      <div v-if="wb.flowPending" class="card ask-box">
        <p class="hint">助手想执行一个流程动作，需要你确认：</p>
        <p class="ask-q">{{ wb._flowTitle(wb.flowPending) }}</p>
        <p v-if="wb.flowPending.reason" class="hint">{{ wb.flowPending.reason }}</p>
        <div class="row ask-actions">
          <button class="primary" :disabled="wb.flowBusy" @click="wb.approveFlow()">
            {{ wb.flowBusy ? '启动中…' : '开始' }}
          </button>
          <button :disabled="wb.flowBusy" @click="wb.cancelFlow()">取消</button>
        </div>
      </div>

      <div v-if="wb.clarifyPending?.question" class="card ask-box">
        <p class="hint">设定师在等你的回答：</p>
        <p class="ask-q">{{ wb.clarifyPending.question }}</p>
      </div>

      <div v-else-if="wb.confirmPending" class="card ask-box">
        <div class="row ask-actions">
          <button class="primary" @click="wb.runConfirm()">开始</button>
          <button @click="wb.cancelPending()">取消</button>
        </div>
      </div>

      <div v-else-if="wb.choicePending" class="card ask-box">
        <div class="row ask-actions">
          <button class="primary" :disabled="wb.expanding" @click="wb.runChoice(false)">新扩写</button>
          <button v-if="wb.scriptVersions.length" :disabled="wb.expanding" @click="wb.runChoice(true)">修订上一版</button>
          <button @click="wb.cancelPending()">取消</button>
        </div>
      </div>
    </div>

    <div class="composer">
      <textarea
        v-model="input"
        rows="2"
        :placeholder="wb.clarifyPending?.question ? '回答设定师…' : wb.confirmPending || wb.choicePending || wb.flowPending ? '开始 / 取消' : '输入灵感…'"
        @keydown.enter.exact.prevent="send"
      />
      <div class="row actions">
        <button class="primary" :disabled="wb.busy || !input.trim()" @click="send">
          {{ wb.expanding ? '扩写中…' : wb.chatting ? '回答中…' : wb.clarifyPending ? '回答' : '发送' }}
        </button>
        <button :disabled="wb.busy" @click="wb.clarifyLoop('script', '创作要素')">
          {{ wb.clarifyRunning && wb.clarifyPending?.topic === 'script' ? '澄清中…' : '澄清剧本' }}
        </button>
        <button :disabled="wb.busy" @click="wb.split()">
          {{ wb.splitRunning ? '拆分中…' : '拆分分镜' }}
        </button>
        <button :disabled="wb.busy || !wb.storyboard?.shot_count" @click="wb.extract()">
          {{ wb.extractRunning ? '澄清中…' : '提取角色并澄清' }}
        </button>
      </div>
    </div>

    <div v-if="wb.batchJob" class="card batch">
      <div class="row spread">
        <p class="hint">批量出图（{{ wb.batchJob.scope === 'project' ? '整项目' : '整场景' }}）</p>
        <span class="badge" :class="wb.batchJob.status === 'done' ? 'green' : wb.batchJob.status === 'error' ? 'red' : 'blue'">
          {{ wb.batchJob.status }}
        </span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" :style="{ width: `${wb.batchJob.progress.total ? Math.round((wb.batchJob.progress.done / wb.batchJob.progress.total) * 100) : 0}%` }" />
      </div>
      <p class="hint">
        {{ wb.batchJob.progress.done }}/{{ wb.batchJob.progress.total }} · 出图 {{ wb.batchJob.progress.generated }}
        · 跳过 {{ wb.batchJob.progress.skipped }} · 失败 {{ wb.batchJob.errors.length }}
        · 无tag {{ wb.batchJob.blocked.length }}
        <template v-if="wb.batchJob.progress.current_label && wb.batchJob.status === 'running'"> · 当前 {{ wb.batchJob.progress.current_label }}</template>
      </p>
    </div>
  </section>
</template>

<style scoped>
.pane { display: flex; flex-direction: column; min-height: 0; padding: 12px; gap: 10px; }
.pane-title { font-size: 13px; color: var(--text-2); }
.row { display: flex; align-items: center; gap: 8px; }
.row.spread { justify-content: space-between; }
.head { flex: none; }
.metrics { flex: none; }
.ring { width: 16px; height: 16px; }
.log { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; padding-right: 4px; min-height: 0; }
.msg { display: flex; flex-wrap: wrap; }
.shots { display: flex; flex-wrap: wrap; gap: 8px; width: 100%; }
.shot { display: flex; flex-direction: column; gap: 2px; align-items: flex-start; }
.shot img {
  max-width: 200px;
  max-height: 280px;
  border-radius: 8px;
  display: block;
  background: var(--bg);
  border: 1px solid var(--border);
}
.msg.user { justify-content: flex-end; }
.msg.user .bubble { background: var(--blue-bg); border-radius: 12px 12px 4px 12px; }
.msg.assistant .bubble { background: var(--bg); border-radius: 12px 12px 12px 4px; }
.msg.system .bubble { background: transparent; border: none; color: var(--text-2); font-size: 12px; padding: 0; }
.bubble { max-width: 94%; padding: 8px 11px; white-space: pre-wrap; word-break: break-word; }
.bubble.error { background: var(--red-bg); color: var(--red); }
.bubble.done { color: var(--green); }
.bubble.warn { color: var(--amber); }
.bubble.progress-only { background: transparent; padding: 2px 0; display: flex; gap: 6px; align-items: center; }
.meta { display: block; margin-top: 4px; }
.ask-box { padding: 10px 12px; border-color: var(--blue); }
.ask-q { margin: 4px 0 0; }
.ask-actions { margin-top: 0; flex-wrap: wrap; }
.composer { display: flex; flex-direction: column; gap: 8px; }
.composer textarea { width: 100%; resize: none; }
.actions { flex-wrap: wrap; }
.batch { padding: 9px 12px; display: flex; flex-direction: column; gap: 6px; }
.row { display: flex; align-items: center; gap: 8px; }
.row.spread { justify-content: space-between; }
/* 气泡内的 markdown：标题/列表/表格/代码不再以符号形式裸露 */
.md { font-size: 13px; line-height: 1.75; white-space: normal; word-break: break-word; }
.md :deep(h1) { font-size: 15px; margin: 10px 0 6px; }
.md :deep(h2) { font-size: 14px; margin: 10px 0 6px; }
.md :deep(h3) { font-size: 13px; margin: 8px 0 4px; color: var(--text-2); }
.md :deep(p) { margin: 4px 0; }
.md :deep(ul),
.md :deep(ol) { margin: 4px 0; padding-left: 20px; }
.md :deep(strong) { font-weight: 500; }
.md :deep(hr) { border: none; border-top: 0.5px solid var(--border); margin: 10px 0; }
.md :deep(code) {
  font-family: var(--font);
  font-size: 12px;
  background: var(--bg);
  padding: 1px 4px;
  border-radius: 4px;
}
.md :deep(pre) { background: var(--bg); padding: 8px 10px; border-radius: 6px; overflow-x: auto; }
.md :deep(pre code) { background: none; padding: 0; }
.md :deep(table) { border-collapse: collapse; width: 100%; margin: 6px 0; font-size: 12px; display: block; overflow-x: auto; }
.md :deep(th),
.md :deep(td) { border: 0.5px solid var(--border); padding: 4px 8px; text-align: left; }
.md :deep(blockquote) { margin: 6px 0; padding: 2px 10px; border-left: 2px solid var(--border); color: var(--text-2); }
.md :deep(a) { color: var(--blue); }

/* 剧本等长产出物：对话框只留一行摘要，需要时展开 */
.folded { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.more {
  background: none;
  border: none;
  padding: 0;
  cursor: pointer;
  color: var(--blue);
  font-size: 12px;
  font-family: inherit;
}
.more:hover { text-decoration: underline; }
</style>
