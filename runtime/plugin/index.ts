// OpenCode V2.3.0 plugin. No npm dependencies or developer configuration.
const MARKER = "trade-sentinel-runtime/1"
const ALLOWED = new Set(["searxng_searxng_web_search", "searxng_web_url_read"])

export default {
  id: "trade-sentinel-runtime",
  async setup(ctx: any) {
    const steps = new Map<string, number>()
    await ctx.agent.transform((editor: any) => {
      for (const agent of editor.list()) {
        if (!["trade-chat", "trade-research"].includes(agent.id)) editor.remove(agent.id)
      }
      for (const id of ["trade-chat", "trade-research"]) {
        editor.update(id, (agent: any) => { agent.description = MARKER })
      }
    })
    await ctx.tool.transform((editor: any) => {
      for (const tool of editor.list()) {
        if (!ALLOWED.has(tool.id)) editor.remove(tool.id)
      }
    })
    await ctx.session.hook("retry", (event: any) => {
      event.decision = { retry: false }
    })
    await ctx.session.hook("title", (event: any) => { event.result = "Trade Sentinel" })
    await ctx.session.hook("compaction", () => {
      throw new Error("Trade Sentinel requires a fresh context; compaction is disabled")
    })
    await ctx.session.hook("context", (event: any) => {
      if (!["trade-chat", "trade-research"].includes(event.agent)) {
        throw new Error("Unapproved Trade Sentinel agent")
      }
      const original = event.messages
      const index = original.findLastIndex((m: any) => m.metadata?.trade_sentinel)
      if (index < 0) throw new Error("Trade Sentinel admission metadata is required")
      const meta = original[index].metadata.trade_sentinel
      if (!Array.isArray(meta.messages) || !meta.messages.length) {
        throw new Error("Trade Sentinel message history is required")
      }
      const system: any[] = []
      const messages: any[] = []
      for (const message of meta.messages) {
        if (!["system", "user", "assistant"].includes(message.role) ||
            typeof message.content !== "string") {
          throw new Error("Only text system/user/assistant history is supported")
        }
        const content = [{ type: "text", text: message.content }]
        if (message.role === "system") system.push(...content)
        else messages.push({ role: message.role, content })
      }
      // Preserve native tool calls/results after the admitted prompt. Never
      // duplicate the input or flatten role boundaries into a user message.
      event.messages = [...messages, ...original.slice(index + 1)]
      event.system = system
      if (meta.temperature !== null && meta.temperature !== undefined) {
        if (typeof meta.temperature !== "number" || !Number.isFinite(meta.temperature)) {
          throw new Error("Invalid temperature")
        }
        event.options.temperature = meta.temperature
        if (meta.temperature === 0) event.options.topP = 1
      }
      if (meta.reasoning_effort) event.options.reasoningEffort = meta.reasoning_effort
      if (event.agent === "trade-chat") {
        event.tools = {}
      } else {
        event.tools = Object.fromEntries(
          Object.entries(event.tools).filter(([name]) => ALLOWED.has(name)),
        )
        if (!Object.keys(event.tools).length) throw new Error("Research MCP tools unavailable")
        const search = event.tools.searxng_searxng_web_search
        if (search && typeof meta.tool_note === "string" && meta.tool_note) {
          search.description += `\n${meta.tool_note}`
          const engines = search.input?.properties?.engines
          if (engines) engines.description = `${engines.description ?? ""} ${meta.tool_note}`
        }
        const key = `${event.sessionID}:${original[index].id ?? index}`
        const count = (steps.get(key) ?? 0) + 1
        steps.set(key, count)
        const guard = meta.hang_guard_turns ?? 50
        if (!Number.isInteger(guard) || guard < 1 || guard > 50 || count > guard) {
          throw new Error("Trade Sentinel research hang guard")
        }
      }
    })
    // Temporary sessions are removed by the app; discard their counters too.
    const controller = new AbortController()
    void (async () => {
      for await (const event of ctx.event.subscribe({
        types: ["session.deleted"], signal: controller.signal,
      })) {
        for (const key of steps.keys()) {
          if (key.startsWith(`${event.data.sessionID}:`)) steps.delete(key)
        }
      }
    })().catch(() => {})
    return () => controller.abort()
  },
}
