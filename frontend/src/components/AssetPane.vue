<script setup>
// 右栏：角色卡 | 资产（胶囊切换）。资产内部再按 角色/镜头 胶囊过滤，
// 展示方式走资源管理器式查看下拉（大/中/小图标、列表、详细信息）；点击缩略图开灯箱预览。
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { api, importAsset } from '../api/client'
import { useWorkbench } from '../stores/workbench'

const wb = useWorkbench()
const tab = ref('chars') // 'chars' | 'assets'
const kindTab = ref('character') // 资产子胶囊：'character' | 'shot'
const view = ref('md') // 'lg' | 'md' | 'sm' | 'list' | 'detail'
const menuOpen = ref(false)
const menuRef = ref(null)
const assets = ref([])
const generating = ref(new Set())
const genErr = ref({})
const importing = ref(false)
const importFile = ref(null)
const selectedChar = ref(null) // 导入目标角色

const VIEWS = [
  { key: 'lg', label: '大图标' },
  { key: 'md', label: '中图标' },
  { key: 'sm', label: '小图标' },
  { key: 'list', label: '列表' },
  { key: 'detail', label: '详细信息' },
]

const filtered = computed(() => assets.value.filter((a) => a.kind === kindTab.value))
const viewLabel = computed(() => VIEWS.find((v) => v.key === view.value)?.label || '中图标')

async function refresh() {
  if (!wb.projectId) return
  try {
    assets.value = (await api.assets(wb.projectId)).assets
  } catch {
    assets.value = []
  }
}

onMounted(() => {
  refresh()
  document.addEventListener('click', onDocClick)
  watch(() => [wb.storyboard?.shot_count, wb.characters.length, wb.batchJob?.status], refresh)
})
onBeforeUnmount(() => document.removeEventListener('click', onDocClick))

function onDocClick(e) {
  if (menuOpen.value && menuRef.value && !menuRef.value.contains(e.target)) menuOpen.value = false
}

function refAsset(c) {
  return assets.value.find((a) => a.id === c.ref_asset_id) || null
}
const isRef = (a) => wb.characters.some((c) => c.ref_asset_id === a.id)
const charOf = (a) => wb.characters.find((c) => c.id === a.ref_id)

async function generateChar(c) {
  generating.value.add(c.id)
  delete genErr.value[c.id]
  try {
    await wb.generateCharacterImage(c.id)
    await wb.refreshCharacters()
    await refresh()
  } catch (e) {
    genErr.value[c.id] = e.message
  } finally {
    generating.value.delete(c.id)
  }
}

async function setRef(c, assetId) {
  try {
    await api.setRef(c.id, assetId)
    await wb.refreshCharacters()
  } catch (e) {
    genErr.value[c.id] = e.message
  }
}

function pickFile(e) {
  importFile.value = e.target.files[0]
}

async function doImport() {
  if (!importFile.value || !selectedChar.value) return
  importing.value = true
  try {
    await importAsset(wb.projectId, 'character', selectedChar.value, importFile.value)
    await wb.refreshCharacters()
    await refresh()
    importFile.value = null
  } catch (e) {
    genErr.value[selectedChar.value] = e.message
  } finally {
    importing.value = false
  }
}

function charName(a) {
  return wb.characters.find((c) => c.id === a.ref_id)?.name || `#${a.ref_id}`
}
function fmtTime(a) {
  return (a.created_at || '').replace('T', ' ').slice(0, 16)
}
</script>

<template>
  <section class="pane card">
    <div class="row head">
      <div class="seg">
        <button :class="{ on: tab === 'chars' }" @click="tab = 'chars'">角色卡</button>
        <button :class="{ on: tab === 'assets' }" @click="tab = 'assets'">资产</button>
      </div>
    </div>

    <!-- 角色卡 -->
    <div v-if="tab === 'chars'" class="scroll">
      <div v-if="!wb.characters.length" class="hint">还没有角色卡</div>

      <article v-for="c in wb.characters" :key="c.id" class="card char">
        <div class="row">
          <img
            v-if="c.ref_asset_id && refAsset(c)"
            class="ref-img clickable"
            :src="`/api/assets/${c.ref_asset_id}/file`"
            alt=""
            @click="wb.openPreview(refAsset(c))"
          />
          <div v-else class="ref-img placeholder">无基准图</div>
          <div class="col grow">
            <div class="row spread">
              <h4>{{ c.name }}</h4>
              <button
                :disabled="generating.has(c.id) || wb.comfyOnline === false"
                @click="generateChar(c)"
              >
                {{ generating.has(c.id) ? '出图中…' : c.ref_asset_id ? '重生成' : '生成形象图' }}
              </button>
            </div>
            <p class="hint anchor">{{ c.anchor || c.bio || '（澄清后生成锚点串）' }}</p>
            <p v-if="genErr[c.id]" class="badge red">{{ genErr[c.id] }}</p>
          </div>
        </div>
        <label class="row pick">
          <input type="radio" name="import-target" :value="c.id" v-model="selectedChar" />
          <span class="hint">导入目标</span>
        </label>
      </article>

      <div class="import card">
        <div class="row spread">
          <p class="hint">手动导入</p>
          <span class="hint">{{ selectedChar ? wb.characters.find(c => c.id === selectedChar)?.name : '' }}</span>
        </div>
        <input type="file" accept=".png,.jpg,.jpeg,.webp" @change="pickFile" />
        <button :disabled="!importFile || !selectedChar || importing" @click="doImport">
          {{ importing ? '导入中…' : '登记为角色图' }}
        </button>
      </div>
    </div>

    <!-- 资产 -->
    <div v-else class="col assets">
      <div class="row spread toolbar">
        <div class="seg sub">
          <button :class="{ on: kindTab === 'character' }" @click="kindTab = 'character'">角色图</button>
          <button :class="{ on: kindTab === 'shot' }" @click="kindTab = 'shot'">镜头图</button>
        </div>
        <div ref="menuRef" class="vwrap">
          <button class="vbtn" @click="menuOpen = !menuOpen">
            <span>查看</span>
            <span class="hint">{{ viewLabel }}</span>
            <svg width="8" height="8" viewBox="0 0 8 8"><path d="M1 2.5 L4 5.5 L7 2.5" stroke="currentColor" stroke-width="1.2" fill="none" stroke-linecap="round"/></svg>
          </button>
          <div v-if="menuOpen" class="vmenu">
            <button
              v-for="v in VIEWS"
              :key="v.key"
              :class="{ on: view === v.key }"
              @click="view = v.key; menuOpen = false"
            >
              <svg v-if="v.key === 'lg'" width="12" height="12" viewBox="0 0 12 12"><rect x="1.5" y="1.5" width="9" height="9" rx="1.2" fill="currentColor"/></svg>
              <svg v-else-if="v.key === 'md'" width="12" height="12" viewBox="0 0 12 12"><rect x="1" y="1" width="4.4" height="4.4" rx="0.8" fill="currentColor"/><rect x="6.6" y="1" width="4.4" height="4.4" rx="0.8" fill="currentColor"/><rect x="1" y="6.6" width="4.4" height="4.4" rx="0.8" fill="currentColor"/><rect x="6.6" y="6.6" width="4.4" height="4.4" rx="0.8" fill="currentColor"/></svg>
              <svg v-else-if="v.key === 'sm'" width="12" height="12" viewBox="0 0 12 12"><rect v-for="i in 9" :key="i" :x="0.8 + ((i - 1) % 3) * 3.8" :y="0.8 + Math.floor((i - 1) / 3) * 3.8" width="2.8" height="2.8" rx="0.5" fill="currentColor"/></svg>
              <svg v-else-if="v.key === 'list'" width="12" height="12" viewBox="0 0 12 12"><rect x="1" y="1.6" width="10" height="1.6" rx="0.8" fill="currentColor"/><rect x="1" y="5.2" width="10" height="1.6" rx="0.8" fill="currentColor"/><rect x="1" y="8.8" width="10" height="1.6" rx="0.8" fill="currentColor"/></svg>
              <svg v-else width="12" height="12" viewBox="0 0 12 12"><circle cx="1.8" cy="2.4" r="1.1" fill="currentColor"/><circle cx="1.8" cy="6" r="1.1" fill="currentColor"/><circle cx="1.8" cy="9.6" r="1.1" fill="currentColor"/><rect x="4.4" y="1.6" width="6.6" height="1.6" rx="0.8" fill="currentColor"/><rect x="4.4" y="5.2" width="6.6" height="1.6" rx="0.8" fill="currentColor"/><rect x="4.4" y="8.8" width="6.6" height="1.6" rx="0.8" fill="currentColor"/></svg>
              <span>{{ v.label }}</span>
            </button>
          </div>
        </div>
      </div>

      <p class="hint count" />

      <!-- 图标网格（大/中/小） -->
      <div v-if="['lg', 'md', 'sm'].includes(view)" class="grid" :class="view">
        <figure
          v-for="a in filtered"
          :key="a.id"
          class="thumb"
          :class="{ ref: isRef(a) }"
          @click="wb.openPreview(a)"
        >
          <div class="img-wrap">
            <img :src="`/api/assets/${a.id}/file`" alt="" loading="lazy" />
            <button
              v-if="a.kind === 'character' && !isRef(a)"
              class="set-ref"
              @click.stop="setRef(charOf(a), a.id)"
            >设基准</button>
          </div>
          <figcaption class="hint">#{{ a.id }}</figcaption>
        </figure>
        <p v-if="!filtered.length" class="hint">暂无资产</p>
      </div>

      <!-- 列表 -->
      <div v-else-if="view === 'list'" class="rows">
        <button v-for="a in filtered" :key="a.id" class="row-item" @click="wb.openPreview(a)">
          <img :src="`/api/assets/${a.id}/file`" alt="" loading="lazy" />
          <span class="row-text">
            <span class="row-name">{{ a.kind === 'character' ? charName(a) : `镜头 #${a.ref_id}` }}</span>
            <span class="hint">asset {{ a.id }} · seed {{ a.seed ?? '—' }} · {{ a.template_name }}</span>
          </span>
        </button>
        <p v-if="!filtered.length" class="hint">暂无资产</p>
      </div>

      <!-- 详细信息 -->
      <div v-else class="detail">
        <div class="d-head hint"><span>图</span><span>ID</span><span>关联</span><span>seed</span><span>模板</span><span>时间</span></div>
        <button v-for="a in filtered" :key="a.id" class="d-row" @click="wb.openPreview(a)">
          <span><img class="d-thumb" :src="`/api/assets/${a.id}/file`" alt="" loading="lazy" /></span>
          <span class="mono">{{ a.id }}</span>
          <span>{{ a.kind === 'character' ? charName(a) : `镜头 #${a.ref_id}` }}</span>
          <span class="mono">{{ a.seed ?? '—' }}</span>
          <span class="hint">{{ a.template_name }}</span>
          <span class="hint">{{ fmtTime(a) }}</span>
        </button>
        <p v-if="!filtered.length" class="hint">暂无资产</p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.pane { display: flex; flex-direction: column; min-height: 0; padding: 12px; gap: 10px; overflow: hidden; }
.row { display: flex; align-items: center; gap: 8px; }
.row.spread { justify-content: space-between; }
.col { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.head { flex: none; }
.grow { flex: 1; min-width: 0; }
.scroll { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; min-height: 0; }

.char { padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; }
.ref-img {
  width: 64px; height: 64px; border-radius: var(--radius-sm);
  object-fit: cover; flex: none; background: var(--bg);
  display: flex; align-items: center; justify-content: center;
  font-size: 10px; color: var(--text-3);
}
.ref-img.clickable { cursor: zoom-in; }
.char h4 { font-size: 13px; margin: 0; font-weight: 500; }
.anchor { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.pick { font-size: 11px; color: var(--text-3); }
.import { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
.import input[type="file"] { font-size: 11px; }

.assets { flex: 1; overflow: hidden; min-height: 0; }
.toolbar { flex: none; }
.seg.sub button { padding: 3px 12px; }
.count { flex: none; }
.grid { flex: 1; overflow-y: auto; display: grid; gap: 8px; align-content: start; }
.grid.lg { grid-template-columns: repeat(auto-fill, minmax(108px, 1fr)); }
.grid.md { grid-template-columns: repeat(auto-fill, minmax(76px, 1fr)); }
.grid.sm { grid-template-columns: repeat(auto-fill, minmax(52px, 1fr)); }
.thumb { margin: 0; display: flex; flex-direction: column; gap: 2px; cursor: zoom-in; }
.img-wrap { position: relative; }
.thumb img { width: 100%; aspect-ratio: 3/4; object-fit: cover; border-radius: 6px; border: 0.5px solid var(--border); display: block; }
.thumb.ref img { border: 1.5px solid var(--blue); }
.grid.sm figcaption { display: none; }
.set-ref {
  position: absolute;
  right: 4px;
  bottom: 4px;
  font-size: 10px;
  padding: 2px 8px;
  background: rgba(255, 255, 255, 0.92);
  border-radius: 7px;
  opacity: 0;
  transition: opacity 0.15s;
}
.thumb:hover .set-ref { opacity: 1; }

.rows { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; }
.row-item {
  display: flex; align-items: center; gap: 10px;
  border: none; background: transparent; text-align: left;
  padding: 5px 8px; border-radius: var(--radius-sm);
}
.row-item:hover { background: var(--bg); }
.row-item img { width: 34px; height: 44px; object-fit: cover; border-radius: 5px; border: 0.5px solid var(--border); flex: none; }
.row-text { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
.row-name { font-size: 12px; }

.detail { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
.d-head, .d-row {
  display: grid;
  grid-template-columns: 44px 52px 1.2fr 1fr 0.8fr 1.1fr;
  gap: 8px; align-items: center; text-align: left;
}
.d-head { padding: 4px 8px; position: sticky; top: 0; background: var(--card); }
.d-row {
  border: none; background: transparent;
  padding: 4px 8px; border-radius: var(--radius-sm); font-size: 12px;
}
.d-row:hover { background: var(--bg); }
.d-thumb { width: 36px; height: 46px; object-fit: cover; border-radius: 5px; border: 0.5px solid var(--border); display: block; cursor: zoom-in; }
.mono { font-family: var(--mono); font-size: 11px; }
</style>
