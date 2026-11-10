import { execFileSync } from "node:child_process"
import {
  Agent,
  Cursor,
  type Run,
  type SDKAgent,
  type SDKMessage,
  type SDKModel,
  type TokenUsage as SdkTokenUsage,
} from "@cursor/sdk"

export type ModelSelection = {
  id: string
  params?: Array<{ id: string; value: string }>
}

export type AgentEvent =
  | { type: "assistant_delta"; text: string }
  | { type: "thinking"; text: string }
  | {
      type: "tool"
      callId?: string
      name: string
      params?: string
      status: "requested" | "running" | "completed" | "error"
    }
  | {
      type: "status"
      status: "CREATING" | "RUNNING" | "FINISHED" | "ERROR" | "CANCELLED" | "EXPIRED"
      message?: string
    }
  | { type: "task"; status?: string; text?: string }
  | {
      type: "result"
      status: "finished" | "error" | "cancelled"
      durationMs?: number
      usage?: TurnUsage
    }

export type TurnUsage = {
  inputTokens: number
  outputTokens: number
  cacheReadTokens: number
  cacheWriteTokens: number
  totalTokens: number
  reasoningTokens?: number
}

export type ModelChoice = {
  label: string
  value: ModelSelection
  description?: string
}

export type ExecutionMode = "cloud" | "local"

export type CancelRunResult =
  | { cancelled: true }
  | { cancelled: false; reason: string }

export class SessionClosed extends Error {
  constructor() {
    super("Session closed.")
    this.name = "SessionClosed"
  }
}

export type CodingAgentOptions = {
  apiKey: string
  cwd: string
  model: ModelSelection
  force: boolean
  executionMode?: ExecutionMode
}

export type SessionBoot = {
  readonly session: Promise<CodingAgentSession>
  dispose(): Promise<void>
}

type CloudRepository = {
  url: string
  startingRef?: string
}

type Binding =
  | { mode: "local"; agent: SDKAgent; model: ModelSelection }
  | {
      mode: "cloud"
      agent: SDKAgent
      model: ModelSelection
      repository: CloudRepository
    }

type Readiness =
  | { tag: "booting" }
  | { tag: "live"; binding: Binding; run: Run | null }
  | {
      tag: "closed"
      done: Promise<void>
      releaseBoot: (() => void) | null
    }

type ReadyDeferred = {
  promise: Promise<CodingAgentSession>
  resolve: (session: CodingAgentSession) => void
  reject: (error: unknown) => void
}

const AGENT_INSTRUCTIONS = [
  "You are a lightweight coding agent running from a terminal.",
  "Work in the configured workspace.",
  "Help the user inspect, edit, and validate code with small focused changes.",
  "Before changing files, understand the surrounding code and preserve unrelated user work.",
  "Keep progress updates concise and summarize the result clearly.",
].join("\n")

const RUN_IN_PROGRESS = "Wait for the current run to finish."
const MODE_SWITCH_IN_PROGRESS =
  "Wait for the current run to finish before switching execution mode."

class Lifetime {
  private readiness: Readiness = { tag: "booting" }
  private desiredModel: ModelSelection
  private readonly apiKey: string
  private readonly cwd: string
  private readonly force: boolean
  private tail: Promise<void> = Promise.resolve()
  private readonly ready: ReadyDeferred

  constructor(options: CodingAgentOptions) {
    this.apiKey = options.apiKey
    this.cwd = options.cwd
    this.force = options.force
    this.desiredModel = options.model
    this.ready = deferReady()
    const mode = options.executionMode ?? "local"
    void this.enqueue(() => this.boot(mode))
  }

  get session(): Promise<CodingAgentSession> {
    return this.ready.promise
  }

  dispose(): Promise<void> {
    const current = this.readiness
    if (current.tag === "closed") {
      return current.done
    }

    if (current.tag === "booting") {
      const closed = deferredVoid()
      this.readiness = {
        tag: "closed",
        done: closed.promise,
        releaseBoot: closed.resolve,
      }
      this.ready.reject(new SessionClosed())
      return closed.promise
    }

    const agent = current.binding.agent
    const closed = deferredVoid()
    this.readiness = { tag: "closed", done: closed.promise, releaseBoot: null }
    void this.enqueue(async () => {
      await agent[Symbol.asyncDispose]()
    }).then(closed.resolve, closed.resolve)
    return closed.promise
  }

  get model(): ModelSelection {
    return this.desiredModel
  }

  setModel(model: ModelSelection): void {
    this.desiredModel = model
  }

  accountApiKey(): string {
    return this.apiKey
  }

  executionTarget(): string {
    const binding = this.requireLive().binding
    return binding.mode === "local" ? this.cwd : formatCloudRepository(binding.repository)
  }

  requireLive(): Extract<Readiness, { tag: "live" }> {
    if (this.readiness.tag !== "live") {
      throw new SessionClosed()
    }
    return this.readiness
  }

  private activeOp = false

  enqueue<T>(op: () => Promise<T>): Promise<T> {
    if (this.activeOp) {
      throw new Error("Lifetime operation already running")
    }

    const run = this.tail.then(
      () => this.runExclusive(op),
      () => this.runExclusive(op),
    )
    this.tail = run.then(
      () => {},
      () => {},
    )
    return run
  }

  private async runExclusive<T>(op: () => Promise<T>): Promise<T> {
    this.activeOp = true
    try {
      return await op()
    } finally {
      this.activeOp = false
    }
  }

  async retargetIfStale(): Promise<void> {
    const live = this.requireLive()
    const desiredKey = targetKey(live.binding.mode, this.desiredModel)
    if (desiredKey === targetKey(live.binding.mode, live.binding.model)) {
      return
    }
    await this.commitBinding(live.binding.mode, this.desiredModel, false)
  }

  async commitBinding(
    mode: ExecutionMode,
    model: ModelSelection,
    forceNew: boolean,
  ): Promise<void> {
    const before = this.readiness
    if (before.tag === "closed") {
      throw new SessionClosed()
    }

    const previous = before.tag === "live" ? before.binding : null
    if (
      previous &&
      !forceNew &&
      targetKey(previous.mode, previous.model) === targetKey(mode, model)
    ) {
      return
    }

    const binding = await this.instantiate(mode, model)
    const after = this.readiness
    const stillWaiting =
      (previous === null && after.tag === "booting") ||
      (previous !== null && after.tag === "live" && after.binding === previous)

    if (!stillWaiting) {
      await binding.agent[Symbol.asyncDispose]()
      throw new SessionClosed()
    }

    this.readiness = {
      tag: "live",
      binding,
      run: after.tag === "live" ? after.run : null,
    }

    if (previous) {
      await previous.agent[Symbol.asyncDispose]()
    }
  }

  private async instantiate(mode: ExecutionMode, model: ModelSelection): Promise<Binding> {
    const options = {
      apiKey: this.apiKey,
      name: "Lightweight coding agent",
      model,
    }

    if (mode === "local") {
      const agent = await Agent.create({
        ...options,
        local: { cwd: this.cwd },
      })
      return { mode: "local", agent, model }
    }

    const repository = detectCloudRepository(this.cwd)
    const agent = await Agent.create({
      ...options,
      cloud: { repos: [repository] },
    })
    return { mode: "cloud", agent, model, repository }
  }

  attachRun(run: Run): void {
    const live = this.requireLive()
    if (live.run) {
      throw new Error(RUN_IN_PROGRESS)
    }
    this.readiness = { tag: "live", binding: live.binding, run }
  }

  clearRun(run: Run): void {
    const current = this.readiness
    if (current.tag === "live" && current.run === run) {
      this.readiness = { tag: "live", binding: current.binding, run: null }
    }
  }

  sendOptions(): { model?: ModelSelection; local?: { force: true } } {
    return sendOptionsFor(this.requireLive().binding, this.desiredModel, this.force)
  }

  private async boot(mode: ExecutionMode): Promise<void> {
    try {
      await this.commitBinding(mode, this.desiredModel, true)
      if (this.readiness.tag === "live") {
        this.ready.resolve(createLiveSession(this))
        return
      }
      if (this.readiness.tag === "closed") {
        this.readiness.releaseBoot?.()
      }
    } catch (error) {
      if (this.readiness.tag === "booting") {
        this.readiness = {
          tag: "closed",
          done: Promise.resolve(),
          releaseBoot: null,
        }
        this.ready.reject(error)
        return
      }
      if (this.readiness.tag === "closed") {
        this.readiness.releaseBoot?.()
      }
    }
  }
}

export function openCodingAgent(options: CodingAgentOptions): SessionBoot {
  const lifetime = new Lifetime(options)
  return {
    session: lifetime.session,
    dispose: () => lifetime.dispose(),
  }
}

export interface CodingAgentSession {
  readonly model: ModelSelection
  readonly executionMode: ExecutionMode
  readonly executionTarget: string
  setModel(model: ModelSelection): void
  listModels(): Promise<ModelChoice[]>
  reset(): Promise<void>
  setExecutionMode(mode: ExecutionMode): Promise<void>
  sendPrompt(input: {
    prompt: string
    onEvent: (event: AgentEvent) => void
  }): Promise<void>
  cancelCurrentRun(): Promise<CancelRunResult>
}

class LiveSession implements CodingAgentSession {
  constructor(private readonly lifetime: Lifetime) {}

  get model(): ModelSelection {
    return this.lifetime.model
  }

  get executionMode(): ExecutionMode {
    return this.lifetime.requireLive().binding.mode
  }

  get executionTarget(): string {
    return this.lifetime.executionTarget()
  }

  setModel(model: ModelSelection): void {
    this.lifetime.setModel(model)
  }

  async listModels(): Promise<ModelChoice[]> {
    const models = await Cursor.models.list({ apiKey: this.lifetime.accountApiKey() })
    const choices = disambiguateGlobalDuplicateLabels(
      dedupeModelChoices(models.flatMap(modelToChoices)),
    )

    return choices.length > 0
      ? choices
      : [{ label: this.lifetime.model.id, value: this.lifetime.model }]
  }

  async reset(): Promise<void> {
    await this.lifetime.enqueue(async () => {
      const live = this.lifetime.requireLive()
      if (live.run) {
        throw new Error(RUN_IN_PROGRESS)
      }
      await this.lifetime.commitBinding(live.binding.mode, this.lifetime.model, true)
    })
  }

  async setExecutionMode(mode: ExecutionMode): Promise<void> {
    await this.lifetime.enqueue(async () => {
      const live = this.lifetime.requireLive()
      if (live.run) {
        throw new Error(MODE_SWITCH_IN_PROGRESS)
      }
      await this.lifetime.commitBinding(mode, this.lifetime.model, false)
    })
  }

  async sendPrompt(input: {
    prompt: string
    onEvent: (event: AgentEvent) => void
  }): Promise<void> {
    const run = await this.lifetime.enqueue(async () => {
      const live = this.lifetime.requireLive()
      if (live.run) {
        throw new Error(RUN_IN_PROGRESS)
      }
      await this.lifetime.retargetIfStale()
      const current = this.lifetime.requireLive()
      const started = await current.binding.agent.send(
        buildPrompt(input.prompt),
        this.lifetime.sendOptions(),
      )
      this.lifetime.attachRun(started)
      return started
    })

    try {
      for await (const message of run.stream()) {
        for (const event of projectMessage(message)) {
          input.onEvent(event)
        }
      }

      const result = await run.wait()
      input.onEvent({
        type: "result",
        status: result.status,
        durationMs: result.durationMs,
        usage: readTurnUsage(result.usage),
      })
    } finally {
      this.lifetime.clearRun(run)
    }
  }

  async cancelCurrentRun(): Promise<CancelRunResult> {
    const run = this.lifetime.requireLive().run
    if (!run) {
      return { cancelled: false, reason: "No active run to cancel." }
    }

    if (!run.supports("cancel")) {
      return {
        cancelled: false,
        reason: run.unsupportedReason("cancel") ?? "This run cannot be cancelled.",
      }
    }

    await run.cancel()
    return { cancelled: true }
  }
}

function createLiveSession(lifetime: Lifetime): CodingAgentSession {
  return new LiveSession(lifetime)
}

function targetKey(mode: ExecutionMode, model: ModelSelection): string {
  return JSON.stringify({
    mode,
    model: mode === "cloud" ? modelSelectionKey(model) : undefined,
  })
}

function sendOptionsFor(
  binding: Binding,
  desired: ModelSelection,
  force: boolean,
): { model?: ModelSelection; local?: { force: true } } {
  if (binding.mode === "cloud") {
    return {}
  }

  return {
    model: desired,
    ...(force ? { local: { force: true } } : {}),
  }
}

function projectMessage(message: SDKMessage): AgentEvent[] {
  switch (message.type) {
    case "assistant":
      return message.message.content.map((block) => {
        switch (block.type) {
          case "text":
            return { type: "assistant_delta", text: block.text }
          case "tool_use":
            return {
              type: "tool",
              callId: block.id,
              name: block.name,
              params: summarizeToolArgs(block.name, block.input),
              status: "requested" as const,
            }
          default: {
            const neverBlock: never = block
            return neverBlock
          }
        }
      })
    case "thinking":
      return [{ type: "thinking", text: message.text }]
    case "tool_call":
      return [
        {
          type: "tool",
          callId: message.call_id,
          name: message.name,
          params: summarizeToolArgs(message.name, message.args),
          status: message.status,
        },
      ]
    case "status":
      return [{ type: "status", status: message.status, message: message.message }]
    case "task":
      return [{ type: "task", status: message.status, text: message.text }]
    case "system":
    case "user":
    case "request":
    case "summary":
    case "usage":
      return []
    default: {
      const neverMessage: never = message
      return neverMessage
    }
  }
}

function readTurnUsage(usage: SdkTokenUsage | undefined): TurnUsage | undefined {
  if (!usage) {
    return undefined
  }

  return {
    inputTokens: usage.inputTokens,
    outputTokens: usage.outputTokens,
    cacheReadTokens: usage.cacheReadTokens,
    cacheWriteTokens: usage.cacheWriteTokens,
    totalTokens: usage.totalTokens,
    reasoningTokens: usage.reasoningTokens,
  }
}

function buildPrompt(prompt: string) {
  // Cloud Agent.create rejects systemPrompt. The instructions travel in the user message.
  return [AGENT_INSTRUCTIONS, "", "User task:", prompt].join("\n")
}

function deferReady(): ReadyDeferred {
  let resolve: (session: CodingAgentSession) => void = () => {}
  let reject: (error: unknown) => void = () => {}
  const promise = new Promise<CodingAgentSession>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

function deferredVoid(): { promise: Promise<void>; resolve: () => void } {
  let resolve: () => void = () => {}
  const promise = new Promise<void>((res) => {
    resolve = res
  })
  return { promise, resolve }
}

export function formatModelLabel(model: ModelSelection) {
  const params = model.params?.map((param) => param.value).filter(Boolean)
  return params?.length ? `${model.id} (${params.join(", ")})` : model.id
}

export function formatDuration(ms: number) {
  if (ms < 1000) {
    return `${ms}ms`
  }

  return `${(ms / 1000).toFixed(1)}s`
}

function modelToChoices(model: SDKModel): ModelChoice[] {
  const baseLabel = model.displayName || model.id
  const variants = model.variants ?? []

  if (variants.length === 0) {
    return [
      {
        label: baseLabel,
        value: { id: model.id },
        description: model.description,
      },
    ]
  }

  const choices = variants.map((variant) => ({
    label: buildVariantLabel(model, variant.displayName),
    value: { id: model.id, params: variant.params },
    description: variant.description ?? model.description,
  }))

  return disambiguateDuplicateLabels(dedupeModelChoices(choices), model)
}

function buildVariantLabel(model: SDKModel, variantDisplayName: string) {
  const baseLabel = model.displayName || model.id
  const variantLabel = variantDisplayName.trim()

  if (!variantLabel || labelsMatch(baseLabel, variantLabel)) {
    return baseLabel
  }

  return `${baseLabel} - ${variantLabel}`
}

function disambiguateDuplicateLabels(
  choices: ModelChoice[],
  model: SDKModel,
): ModelChoice[] {
  const labelCounts = choices.reduce((counts, choice) => {
    counts.set(choice.label, (counts.get(choice.label) ?? 0) + 1)
    return counts
  }, new Map<string, number>())

  return choices.map((choice) => {
    if ((labelCounts.get(choice.label) ?? 0) <= 1) {
      return choice
    }

    const paramsLabel = formatParamsLabel(choice.value.params ?? [], model)
    return paramsLabel ? { ...choice, label: `${choice.label} - ${paramsLabel}` } : choice
  })
}

function dedupeModelChoices(choices: ModelChoice[]) {
  const bySelection = new Map<string, ModelChoice>()

  for (const choice of choices) {
    const key = modelSelectionKey(choice.value)
    const existing = bySelection.get(key)

    if (!existing) {
      bySelection.set(key, choice)
      continue
    }

    bySelection.set(key, {
      ...existing,
      description: existing.description ?? choice.description,
    })
  }

  return Array.from(bySelection.values())
}

function disambiguateGlobalDuplicateLabels(choices: ModelChoice[]) {
  const labelCounts = choices.reduce((counts, choice) => {
    counts.set(choice.label, (counts.get(choice.label) ?? 0) + 1)
    return counts
  }, new Map<string, number>())
  const readableKeys = new Set<string>()
  const result: ModelChoice[] = []

  for (const choice of choices) {
    const label =
      (labelCounts.get(choice.label) ?? 0) > 1 ? addSelectionDetail(choice) : choice.label
    const readableKey = normalizeLabel(label)

    if (readableKeys.has(readableKey)) {
      continue
    }

    readableKeys.add(readableKey)
    result.push({ ...choice, label })
  }

  return result
}

function addSelectionDetail(choice: ModelChoice) {
  const detail = selectionDetail(choice.value)

  if (!detail || labelsMatch(choice.label, detail)) {
    return choice.label
  }

  return `${choice.label} - ${detail}`
}

function selectionDetail(selection: ModelSelection) {
  if (selection.params?.length) {
    return selection.params
      .map((param) => labelFromId(param.value))
      .filter(Boolean)
      .join(", ")
  }

  return selection.id
}

function modelSelectionKey(selection: ModelSelection) {
  const params = [...(selection.params ?? [])]
    .sort((left, right) => left.id.localeCompare(right.id))
    .map((param) => `${param.id}=${param.value}`)
    .join("&")

  return params ? `${selection.id}?${params}` : selection.id
}

function detectCloudRepository(cwd: string): CloudRepository {
  const remote = runGit(cwd, ["config", "--get", "remote.origin.url"])

  if (!remote) {
    throw new Error("Cloud mode requires a git repository with remote.origin.url set.")
  }

  const url = normalizeGitHubRemote(remote)

  if (!url) {
    throw new Error("Cloud mode currently expects remote.origin.url to point at GitHub.")
  }

  const branch = runGit(cwd, ["rev-parse", "--abbrev-ref", "HEAD"])
  const startingRef = branch && branch !== "HEAD" ? branch : undefined

  return startingRef ? { url, startingRef } : { url }
}

function runGit(cwd: string, args: string[]) {
  try {
    return execFileSync("git", ["-C", cwd, ...args], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim()
  } catch {
    return undefined
  }
}

function normalizeGitHubRemote(remote: string) {
  const trimmed = remote.trim().replace(/\.git$/, "")
  const sshMatch = trimmed.match(/^git@github\.com:(.+\/.+)$/)
  const sshUrlMatch = trimmed.match(/^ssh:\/\/git@github\.com\/(.+\/.+)$/)
  const httpsMatch = trimmed.match(/^https:\/\/github\.com\/(.+\/.+)$/)
  const repoPath = sshMatch?.[1] ?? sshUrlMatch?.[1] ?? httpsMatch?.[1]

  return repoPath ? `https://github.com/${repoPath}` : undefined
}

function formatCloudRepository(repository: CloudRepository) {
  return repository.startingRef
    ? `${repository.url}#${repository.startingRef}`
    : repository.url
}

function formatParamsLabel(
  params: NonNullable<ModelSelection["params"]>,
  model: SDKModel,
) {
  return params
    .map((param) => {
      const parameter = model.parameters?.find((item) => item.id === param.id)
      const value = parameter?.values.find((item) => item.value === param.value)
      const parameterLabel = parameter?.displayName || labelFromId(param.id)
      const valueLabel = value?.displayName || labelFromId(param.value)

      if (labelsMatch(parameterLabel, valueLabel)) {
        return valueLabel
      }

      return `${parameterLabel}: ${valueLabel}`
    })
    .filter(Boolean)
    .join(", ")
}

function labelsMatch(left: string, right: string) {
  return normalizeLabel(left) === normalizeLabel(right)
}

function normalizeLabel(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "")
}

function labelFromId(id: string) {
  return id
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ")
}

function summarizeToolArgs(toolName: string, args: unknown) {
  if (!args || typeof args !== "object") {
    return undefined
  }

  const record = args as Record<string, unknown>
  const keyGroups = getToolSummaryKeys(toolName)
  const parts: string[] = []

  for (const keys of keyGroups) {
    const part = summarizeFirstValue(record, keys)
    if (part) {
      parts.push(part)
    }
  }

  return parts.length > 0 ? parts.join(" ") : undefined
}

function getToolSummaryKeys(toolName: string) {
  const name = toolName.toLowerCase()

  if (name.includes("read")) {
    return [["path", "filePath", "target_file", "absolutePath"], ["offset"], ["limit"]]
  }

  if (name.includes("glob")) {
    return [["pattern", "glob", "glob_pattern"], ["path", "cwd", "target_directory"]]
  }

  if (name.includes("grep") || name.includes("search")) {
    return [["pattern", "query"], ["path"], ["glob"], ["type"]]
  }

  if (name.includes("shell") || name.includes("terminal") || name.includes("command")) {
    return [["command", "cmd"], ["cwd", "working_directory"]]
  }

  if (name.includes("edit") || name.includes("write") || name.includes("patch")) {
    return [["path", "target_file", "file"], ["instruction"]]
  }

  return [
    ["path", "file", "target_file"],
    ["pattern", "query", "command"],
  ]
}

function summarizeFirstValue(record: Record<string, unknown>, keys: string[]) {
  for (const key of keys) {
    const value = record[key]
    const formatted = formatArgValue(value)

    if (formatted) {
      return `${key}=${formatted}`
    }
  }

  return undefined
}

function formatArgValue(value: unknown): string | undefined {
  if (typeof value === "string") {
    return shortenValue(value.replace(/\s+/g, " ").trim())
  }

  if (typeof value === "number" || typeof value === "boolean") {
    return String(value)
  }

  if (Array.isArray(value)) {
    const items: string[] = value
      .slice(0, 3)
      .map(formatArgValue)
      .filter((item): item is string => Boolean(item))
    return items.length > 0 ? `[${items.join(",")}]` : undefined
  }

  return undefined
}

function shortenValue(value: string, maxLength = 80) {
  if (value.length <= maxLength) {
    return value
  }

  return `${value.slice(0, maxLength - 3)}...`
}
