<script setup>
// 项目列表：建项目 + 进入工作台 + 一键出图（跳工作台并自动开批量任务）
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../api/client'
import { STATUS_LABEL } from '../stores/workbench'

const router = useRouter()
const projects = ref([])
const name = ref('')
const idea = ref('')
const creating = ref(false)
const error = ref('')

async function load() {
  projects.value = await api.listProjects()
}
onMounted(load)

async function create() {
  if (!name.value.trim() || !idea.value.trim()) {
    error.value = '项目名与灵感都不能为空'
    return
  }
  creating.value = true
  error.value = ''
  try {
    const p = await api.createProject({ name: name.value, idea: idea.value })
    name.value = idea.value = ''
    await load()
    router.push(`/projects/${p.id}`)
  } catch (e) {
    error.value = e.message
  } finally {
    creating.value = false
  }
}

function open(p, autostart = false) {
  router.push({ path: `/projects/${p.id}`, query: autostart ? { batch: '1' } : {} })
}
</script>

<template>
  <div class="page">
    <header class="page-head">
      <h1>剧本助手</h1>
      <p class="muted">灵感 → 剧本 → 分镜 → 角色卡 → 出图 → 漫剧包</p>
    </header>

    <section class="card new-card">
      <h3>新建项目</h3>
      <input v-model="name" placeholder="项目名（如：远城合租）" maxlength="128" />
      <textarea v-model="idea" rows="3" placeholder="一段灵感/一个镜头，越具体越好…" />
      <div class="row">
        <button class="primary" :disabled="creating" @click="create">
          {{ creating ? '创建中…' : '创建项目' }}
        </button>
        <span v-if="error" class="badge red">{{ error }}</span>
      </div>
    </section>

    <section class="grid">
      <article v-for="p in projects" :key="p.id" class="card proj">
        <div class="row spread">
          <h3>{{ p.name }}</h3>
          <span class="badge gray">{{ STATUS_LABEL[p.status] || p.status }}</span>
        </div>
        <p class="muted idea">{{ p.idea }}</p>
        <div class="row">
          <button class="primary" @click="open(p)">进入工作台</button>
          <button :disabled="p.status === 'draft'" @click="open(p, true)">一键出图</button>
        </div>
      </article>
      <p v-if="!projects.length" class="hint">暂无项目</p>
    </section>
  </div>
</template>

<style scoped>
.page { max-width: 1080px; margin: 0 auto; padding: 28px 20px 60px; }
.page-head { margin-bottom: 20px; }
.page-head h1 { font-size: 22px; }
.new-card { padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; margin-bottom: 20px; }
.new-card input, .new-card textarea { width: 100%; resize: vertical; }
.row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.row.spread { justify-content: space-between; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }
.proj { padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }
.idea { font-size: 12px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
</style>
