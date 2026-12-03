<script setup>
// 设置：项目（名称/画风锚点）+ 全局模型（服务商/接口地址/模型/Key/上下文窗口）。
// 全局模型保存后后端即时重建 LLM 客户端，所有项目共用。
import { computed, reactive, ref, watch } from 'vue'
import { useWorkbench } from '../stores/workbench'
import Overlay from './Overlay.vue'

const wb = useWorkbench()
const tab = ref('project')

// ---- 项目设置 ----
const name = ref('')
const anchor = ref('')
const saving = ref(false)
const err = ref('')

// ---- 模型设置（全局） ----
const PROVIDERS = [
  { id: 'deepseek', label: 'DeepSeek', url: 'https://api.deepseek.com' },
  { id: 'glm', label: '智谱 GLM', url: 'https://open.bigmodel.cn/api/paas/v4' },
  { id: 'openai', label: 'OpenAI', url: 'https://api.openai.com/v1' },
  { id: 'claude', label: 'Claude', url: 'https://api.anthropic.com/v1' },
  { id: 'gemini', label: 'Gemini', url: 'https://generativelanguage.googleapis.com/v1beta/openai' },
  { id: 'custom', label: '自定义', url: '' },
]
const MODEL_HINTS = {
  deepseek: ['deepseek-flash', 'deepseek-chat', 'deepseek-reasoner'],
  glm: ['glm-4.6', 'glm-4.5', 'glm-4.5-air'],
  openai: ['gpt-4o', 'gpt-4o-mini', 'o3-mini'],
  claude: ['claude-sonnet-4-5', 'claude-opus-4-1', 'claude-haiku-4-5'],
  gemini: ['gemini-2.5-pro', 'gemini-2.5-flash'],
}
const llm = reactive({
  provider: 'custom',
  base_url: '',
  model: '',
  api_key: '',
  context_window: 1000000,
  api_key_set: false,
  source: 'env',
  // P7：联网检索与对话模型解耦（可指向别的服务）
  search_kind: 'auto',
  search_base_url: '',
  search_api_key: '',
  search_api_key_set: false,
})
const savingModel = ref(false)
const modelErr = ref('')

const modelHints = computed(() => MODEL_HINTS[llm.provider] || [])

function detectProvider(url) {
  const clean = (url || '').replace(/\/+$/, '')
  const hit = PROVIDERS.find((p) => p.url && p.url.replace(/\/+$/, '') === clean)
  return hit?.id || 'custom'
}

function fillModelForm() {
  const s = wb.llmSettings
  if (!s) return
  llm.provider = detectProvider(s.base_url)
  llm.base_url = s.base_url
  llm.model = s.model
  llm.api_key = ''
  llm.context_window = s.context_window
  llm.api_key_set = s.api_key_set
  llm.source = s.source
  llm.search_kind = s.search_kind || 'auto'
  llm.search_base_url = s.search_base_url || ''
  llm.search_api_key = ''
  llm.search_api_key_set = !!s.search_api_key_set
}

function onProviderChange() {
  const p = PROVIDERS.find((x) => x.id === llm.provider)
  if (p?.url) llm.base_url = p.url
}

function close() {
  wb.overlay = null
}

watch(
  () => wb.overlay,
  async (v) => {
    if (v !== 'settings') return
    tab.value = 'project'
    if (!wb.llmSettings) await wb.loadLLMSettings()
    fillModelForm()
  },
  { immediate: true }
)

watch(
  () => wb.llmSettings,
  () => {
    if (wb.overlay === 'settings') fillModelForm()
  }
)

watch(
  () => wb.project,
  (p) => {
    if (!p) return
    name.value = p.name
    const sc = p.style_config || {}
    anchor.value = sc.style_anchor ?? sc.style_suffix ?? ''
  },
  { immediate: true }
)

async function save() {
  saving.value = true
  err.value = ''
  try {
    const sc = { ...(wb.project?.style_config || {}) }
    delete sc.style_suffix // 老键名统一收口到 style_anchor
    if (anchor.value.trim()) sc.style_anchor = anchor.value.trim()
    else delete sc.style_anchor
    await wb.saveProject({ name: name.value.trim() || wb.project.name, style_config: sc })
    wb.say('system', '设置已保存', 'done')
    close()
  } catch (e) {
    err.value = e.message
  } finally {
    saving.value = false
  }
}

async function saveModel() {
  savingModel.value = true
  modelErr.value = ''
  try {
    const patch = {
      base_url: llm.base_url.trim(),
      model: llm.model.trim(),
      context_window:
        llm.context_window === '' || llm.context_window == null
          ? undefined
          : Number(llm.context_window),
    }
    if (llm.api_key.trim()) patch.api_key = llm.api_key.trim()
    patch.search_kind = llm.search_kind
    patch.search_base_url = llm.search_base_url.trim()
    if (llm.search_api_key.trim()) patch.search_api_key = llm.search_api_key.trim()
    await wb.saveLLMSettings(patch)
    llm.api_key = ''
    llm.search_api_key = ''
    wb.say('system', '模型设置已保存', 'done')
    close()
  } catch (e) {
    modelErr.value = e.message
  } finally {
    savingModel.value = false
  }
}
</script>

<template>
  <Overlay v-if="wb.overlay === 'settings'" width="560px" @close="close">
    <h3 class="title">设置</h3>
    <div class="seg">
      <button :class="{ on: tab === 'project' }" @click="tab = 'project'">项目</button>
      <button :class="{ on: tab === 'model' }" @click="tab = 'model'">模型</button>
    </div>

    <template v-if="tab === 'project'">
      <label class="field">
        <span>项目名</span>
        <input v-model="name" maxlength="128" />
      </label>
      <label class="field">
        <span>画风锚点串</span>
        <textarea v-model="anchor" rows="4" placeholder="日系漫剧，低饱和冷色，细线条" />
      </label>
      <p v-if="err" class="err">{{ err }}</p>
      <div class="row actions">
        <button class="primary" :disabled="saving" @click="save">{{ saving ? '保存中…' : '保存' }}</button>
        <button @click="close">取消</button>
      </div>
    </template>

    <template v-else>
      <label class="field">
        <span>服务商</span>
        <select v-model="llm.provider" @change="onProviderChange">
          <option v-for="p in PROVIDERS" :key="p.id" :value="p.id">{{ p.label }}</option>
        </select>
      </label>
      <label class="field">
        <span>接口地址</span>
        <input v-model="llm.base_url" placeholder="https://api.deepseek.com" />
      </label>
      <label class="field">
        <span>模型</span>
        <input v-model="llm.model" list="model-hints" placeholder="如 deepseek-flash" />
        <datalist id="model-hints">
          <option v-for="m in modelHints" :key="m" :value="m" />
        </datalist>
      </label>
      <label class="field">
        <span>API Key</span>
        <input
          v-model="llm.api_key"
          type="password"
          autocomplete="new-password"
          :placeholder="llm.api_key_set ? '已配置，留空不修改' : '填入 API Key'"
        />
      </label>
      <label class="field">
        <span>上下文窗口（tokens）</span>
        <input v-model.number="llm.context_window" type="number" min="1000" step="1000" />
      </label>
      <label class="field">
        <span>联网检索</span>
        <select v-model="llm.search_kind">
          <option value="auto">自动（DeepSeek 域名启用）</option>
          <option value="deepseek_tools">DeepSeek Search 接口</option>
          <option value="off">关闭</option>
        </select>
      </label>
      <template v-if="llm.search_kind !== 'off'">
        <label class="field">
          <span>检索接口地址（留空复用上面的）</span>
          <input v-model="llm.search_base_url" placeholder="https://api.deepseek.com/v1" />
        </label>
        <label class="field">
          <span>检索 API Key（留空复用上面的）</span>
          <input
            v-model="llm.search_api_key"
            type="password"
            autocomplete="new-password"
            :placeholder="llm.search_api_key_set ? '已配置，留空不修改' : '留空复用对话模型 Key'"
          />
        </label>
      </template>
      <p v-if="modelErr" class="err">{{ modelErr }}</p>
      <div class="row spread">
        <span class="hint">
          当前 {{ wb.llmSettings?.model || '未配置' }} · {{ wb.llmSettings?.source === 'db' ? '设置页' : '.env' }}
        </span>
        <div class="row">
          <button class="primary" :disabled="savingModel" @click="saveModel">
            {{ savingModel ? '保存中…' : '保存' }}
          </button>
          <button @click="close">取消</button>
        </div>
      </div>
    </template>
  </Overlay>
</template>

<style scoped>
.title { font-size: 14px; }
.field { display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--text-2); }
.field textarea { resize: vertical; }
.field select {
  font-family: inherit;
  font-size: 13px;
  color: var(--text);
  background: var(--card);
  border: 0.5px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 7px 10px;
  outline: none;
}
.field select:focus { border-color: var(--blue); }
.actions { justify-content: flex-end; }
.row { display: flex; align-items: center; gap: 8px; }
.row.spread { justify-content: space-between; }
.err { color: var(--red); font-size: 12px; }
</style>
