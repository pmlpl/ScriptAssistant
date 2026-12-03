import { createRouter, createWebHistory } from 'vue-router'
import ProjectList from './views/ProjectList.vue'
import Workbench from './views/Workbench.vue'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'projects', component: ProjectList },
    { path: '/projects/:id', name: 'workbench', component: Workbench, props: true },
  ],
})
