<script setup>
// 中栏：剧本 | 分镜（胶囊切换）。
// 剧本视图 = markdown 渲染 + 版本选择 + 「对比上一版」行级 diff；
// 分镜视图 = 场景折叠 + 镜头卡（出图/重抽/澄清画面/整场景批量）。
import { computed, ref, watch } from 'vue'
import { diffLines } from 'diff'
import MarkdownIt from 'markdown-it'
import { useWorkbench } from '../stores/workbench'

const wb = useWorkbench()
const tab = ref('shots') // 'script' | 'shots' | 'chars'
const openScenes = ref(new Set())
const generating = ref(new Set()) // 正在出图的 shot id
const genErr = ref({})

// 剧本视图状态
const selVersion = ref(null) // null = 最新
const diffOn = ref(false)
const prevScript = ref(null) // 对比基准（上一版全文）
const md = new MarkdownIt({ html: false, linkify: false })

const rendered = computed(() => {
  const c = wb.script?.content
  return c ? md.render(c) : ''
})

const latestVersion = computed(() => wb.scriptVersions[0]?.version ?? null)
// 后端 /scripts 已按 version 倒序返回，直接用；模板里的 versionsDesc 之前从未定义（P4.2 遗留，点剧本 tab 即报错）
const versionsDesc = computed(() => wb.scriptVersions)
const prevVersion = computed(() => {
  const cur = selVersion.value ?? latestVersion.value
  return cur && cur > 1 ? cur - 1 : null
})

const diffParts = computed(() => {
  if (!diffOn.value || !prevScript.value?.content || !wb.script?.content) return null
  return diffLines(prevScript.value.content, wb.script.content)
})

watch([selVersion, diffOn], async () => {
  await wb.loadScript(selVersion.value)
  prevScript.value = diffOn.value && prevVersion.value
    ? await wb.apiScript(prevVersion.value)
    : null
})

const scriptMeta = computed(() => {
  const c = wb.script?.content
  if (!c) return null
  const v = wb.script.version
  const tag = diffOn.value && prevScript.value ? `v${prevScript.value.version} → v${v}` : `v${v}`
  return `${tag} · ${c.length} 字`
})

function toggle(seq) {
  const s = new Set(openScenes.value)
  s.has(seq) ? s.delete(seq) : s.add(seq)
  openScenes.value = s
}

const firstOpen = computed(() => {
  const s = new Set(openScenes.value)
  if (!s.size && wb.scenes.length) s.add(wb.scenes[0].seq)
  return s
})

function execBits(shot) {
  return [shot.shot_size, shot.camera_move, shot.duration_sec ? `${shot.duration_sec}s` : '', shot.transition]
    .filter(Boolean).join(' · ')
}

async function generate(shot) {
  generating.value.add(shot.id)
  delete genErr.value[shot.id]
  try {
    await wb.generateShotImage(shot.id, {})
    await wb.refreshStoryboard()
  } catch (e) {
    genErr.value[shot.id] = e.message
  } finally {
    generating.value.delete(shot.id)
  }
}
</script>

<template>
  <section class="pane card">
    <div class="row spread head">
      <div class="seg">
        <button :class="{ on: tab === 'script' }" @click="tab = 'script'">剧本</button>
        <button :class="{ on: tab === 'shots' }" @click="tab = 'shots'">分镜</button>
        <button :class="{ on: tab === 'chars' }" @click="tab = 'chars'">角色</button>
      </div>
      <template v-if="tab === 'script'">
        <label v-if="versionsDesc.length > 1" class="row vpick">
          <select v-model.number="selVersion" class="vsel">
            <option :value="null">最新{{ latestVersion ? ` v${latestVersion}` : '' }}</option>
            <option v-for="v in versionsDesc" :key="v.version" :value="v.version">v{{ v.version }}（{{ v.length }} 字）</option>
          </select>
          <button :class="{ primary: diffOn }" :disabled="!prevVersion" @click="diffOn = !diffOn">
            {{ diffOn ? '对比中' : '对比上一版' }}
          </button>
        </label>
        <span v-if="scriptMeta" class="hint">{{ scriptMeta }}</span>
      </template>
      <button
        v-else-if="tab === 'shots'"
        :disabled="wb.busy || !wb.storyboard?.shot_count"
        @click="wb.startBatch('project')"
      >
        整项目出图
      </button>
      <span v-else class="hint">{{ wb.characters.length }} 个角色</span>
    </div>

    <!-- 剧本视图 -->
    <div v-if="tab === 'script'" class="script-view">
      <template v-if="diffOn && diffParts">
        <div v-for="(part, i) in diffParts" :key="i" class="dpart" :class="{ added: part.added, removed: part.removed }">
          <pre>{{ part.value.trimEnd() }}</pre>
        </div>
      </template>
      <div v-else-if="wb.script?.content" class="md" v-html="rendered" />
      <p v-else class="hint empty">还没有剧本</p>
    </div>

    <!-- 角色详情视图：右栏只显示两行锚点，这里完整看小传/锚点/道具/提示词 -->
    <div v-else-if="tab === 'chars'" class="chars-view">
      <p v-if="!wb.characters.length" class="hint empty">还没有角色卡</p>
      <article v-for="c in wb.characters" :key="c.id" class="card char-detail">
        <div class="row spread">
          <span class="row">
            <h4>{{ c.name }}</h4>
            <span class="badge" :class="c.ref_asset_id ? 'green' : 'gray'">
              {{ c.ref_asset_id ? '基准图已就绪' : '无基准图' }}
            </span>
          </span>
          <span v-if="c.props?.length" class="hint">{{ c.props.join(' · ') }}</span>
        </div>
        <template v-if="c.bio">
          <p class="field-label">人物小传</p>
          <p class="char-text">{{ c.bio }}</p>
        </template>
        <p class="field-label">外貌锚点</p>
        <p class="char-text anchor-text">{{ c.anchor || '（澄清后生成锚点串）' }}</p>
        <details v-if="c.appearance_prompt" class="prompt">
          <summary class="hint">形象提示词</summary>
          <p class="mono">{{ c.appearance_prompt }}</p>
        </details>
      </article>
    </div>

    <!-- 分镜视图 -->
    <div v-else class="scenes">
      <div v-if="!wb.storyboard?.shot_count" class="hint empty">还没有分镜</div>
      <div v-for="sc in wb.scenes" :key="sc.id" class="scene">
        <button class="scene-head" @click="toggle(sc.seq)">
          <span class="seq">S{{ String(sc.seq).padStart(2, '0') }}</span>
          <span class="title">{{ sc.title }}</span>
          <span class="hint">{{ sc.shots.length }} 镜</span>
          <span
            class="mini-batch"
            title="整场景批量出图"
            @click.stop="wb.startBatch('scene', sc.id)"
          >整场景出图</span>
        </button>
        <div v-if="firstOpen.has(sc.seq)" class="shots">
          <p v-if="sc.summary" class="hint summary">{{ sc.summary }}</p>
          <article v-for="sh in sc.shots" :key="sh.id" class="card shot">
            <div class="row spread">
              <span class="label">S{{ String(sc.seq).padStart(2, '0') }}_{{ String(sh.seq).padStart(2, '0') }}</span>
              <span class="row">
                <span class="badge" :class="sh.status === 'generated' ? 'green' : 'gray'">
                  {{ sh.status === 'generated' ? '已出图' : '待出图' }}
                </span>
                <button
                  :disabled="wb.busy"
                  @click="wb.clarifyLoop(`shot:${sh.id}`, `S${String(sc.seq).padStart(2, '0')}_${String(sh.seq).padStart(2, '0')}`)"
                >
                  {{ wb.clarifyRunning && wb.clarifyPending?.topic === `shot:${sh.id}` ? '澄清中…' : '澄清画面' }}
                </button>
                <button
                  :disabled="generating.has(sh.id) || !sh.image_prompt_en"
                  @click="generate(sh)"
                >
                  {{ generating.has(sh.id) ? '出图中…' : sh.status === 'generated' ? '重抽' : '出图' }}
                </button>
              </span>
            </div>
            <p v-if="execBits(sh)" class="hint">{{ execBits(sh) }}<template v-if="sh.sfx"> · 音效：{{ sh.sfx }}</template></p>
            <p class="desc">{{ sh.image_desc }}</p>
            <img
              v-if="sh.asset_url"
              :src="sh.asset_url"
              class="thumb"
              alt=""
              title="点击放大"
              @click="wb.preview = { id: sh.asset_id, kind: 'shot', ref_id: sh.id }"
            />
            <p v-if="sh.dialogue" class="hint dialogue">台词：{{ sh.dialogue }}</p>
            <p v-if="genErr[sh.id]" class="badge red err">{{ genErr[sh.id] }}</p>
            <details v-if="sh.image_prompt_en" class="prompt">
              <summary class="hint">英文 tag</summary>
              <p class="mono">{{ sh.image_prompt_en }}</p>
            </details>
          </article>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.pane { display: flex; flex-direction: column; min-height: 0; padding: 12px; gap: 10px; overflow: hidden; }
.row { display: flex; align-items: center; gap: 8px; }
.row.spread { justify-content: space-between; }
.head { flex: none; }

.script-view { flex: 1; overflow-y: auto; min-height: 0; }
.vpick { gap: 6px; flex: none; }
.vsel { font-size: 12px; padding: 4px 8px; }

/* markdown 渲染样式（剧本全文） */
.md { font-size: 13px; line-height: 1.8; color: var(--text); }
.md :deep(h1) { font-size: 17px; margin: 18px 0 8px; }
.md :deep(h2) { font-size: 15px; margin: 16px 0 8px; padding-bottom: 4px; border-bottom: 0.5px solid var(--border); }
.md :deep(h3) { font-size: 13px; margin: 12px 0 6px; color: var(--text-2); }
.md :deep(hr) { border: none; border-top: 0.5px solid var(--border); margin: 14px 0; }
.md :deep(p) { margin: 6px 0; }
.md :deep(ul, ol) { margin: 6px 0; padding-left: 22px; }
.md :deep(strong) { font-weight: 500; }
.md :deep(blockquote) { margin: 8px 0; padding: 2px 12px; border-left: 2px solid var(--border); color: var(--text-2); }

/* 版本对比：行级 diff */
.dpart { border-radius: 6px; margin: 0 0 4px; }.dpart pre {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: var(--font);
  font-size: 12px;
  line-height: 1.7;
}
.dpart.added { background: var(--green-bg); }
.dpart.added pre::before { content: '+ '; color: var(--green); }
.dpart.removed { background: var(--red-bg); }
.dpart.removed pre::before { content: '- '; color: var(--red); }
.dpart.added pre, .dpart.removed pre { padding: 2px 6px; }

.chars-view { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; min-height: 0; }
.char-detail { padding: 12px 14px; display: flex; flex-direction: column; gap: 4px; }
.char-detail h4 { font-size: 13px; font-weight: 500; }
.field-label { font-size: 11px; color: var(--text-3); margin-top: 6px; }
.char-text { font-size: 12.5px; line-height: 1.8; white-space: pre-wrap; word-break: break-word; }
.anchor-text { color: var(--text-2); }

.scenes { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; min-height: 0; }
.empty { margin: auto; text-align: center; }
.scene-head {
  width: 100%;
  display: flex; align-items: center; gap: 10px;
  background: var(--bg); border: none; border-radius: var(--radius-sm);
  padding: 8px 12px; text-align: left;
}
.scene-head:hover { background: #ececf0; }
.seq { font-family: var(--mono); font-size: 11px; color: var(--blue); flex: none; }
.scene-head .title { font-weight: 500; flex: 1; }
.mini-batch {
  font-size: 11px;
  color: var(--blue);
  border: 0.5px solid var(--border);
  border-radius: 8px;
  padding: 2px 8px;
  flex: none;
}
.mini-batch:hover { background: var(--blue-bg); }
.shots { display: flex; flex-direction: column; gap: 8px; padding: 4px 2px 0 10px; }
.summary { padding: 0 4px; }
.shot { padding: 9px 12px; display: flex; flex-direction: column; gap: 5px; }
.label { font-family: var(--mono); font-size: 11px; color: var(--text-3); }
.desc { font-size: 12px; }
.thumb {
  max-height: 160px;
  max-width: 240px;
  border-radius: 8px;
  cursor: zoom-in;
  display: block;
}
.dialogue { white-space: pre-wrap; }
.err { align-self: flex-start; }
.prompt summary { cursor: pointer; }
.mono { font-family: var(--mono); font-size: 11px; color: var(--text-2); word-break: break-all; }
</style>
