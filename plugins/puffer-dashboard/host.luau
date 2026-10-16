--!strict
local ui = tern.ui
local blocks: { [number]: any } = {}

local function text(value: string, style: string?, props: any?): any
	local node = ui.text({ ui.span(value, style) })
	for key, value in props or {} do
		node.p[key] = value
	end
	return node
end

local function metrics(title: string, rows: any, key: string, performance: boolean?): any
	local children = {}
	if title ~= "" then table.insert(children, text(title, "strong accent", { key = "heading" })) end
	for index, row in rows do
		local label = row[1]
		local value = if row[2] == "" then "—" else row[2]
		local cells = {
			text(label, if label:sub(1, 2) == "  " then "muted" else nil, { grow = 1 }),
			text(value, "num"),
		}
		if performance then
			table.insert(cells, text(row[3], "num muted", { min = { w = "4ch" } }))
		end
		table.insert(children, ui.node("row", { key = tostring(index), gap = "sm" }, cells))
	end
	return ui.node("col", { key = key, grow = 1, basis = 0, gap = "xs" }, children)
end

local function decode(raw: string): any
	local value = tern.json.decode(raw)
	assert(type(value) == "table" and value.kind == "puffer-dashboard" and value.schema == 1,
		"Not a supported PufferLib dashboard snapshot")
	assert(value.status == "starting" or value.status == "running" or value.status == "finished"
		or value.status == "failed" or value.status == "disconnected", "Invalid dashboard status")
	if value.dashboard then
		for _, name in { "util", "stats", "perf", "losses", "env" } do
			local rows = value.dashboard[name]
			assert(type(rows) == "table", "Invalid dashboard metrics")
			for _, row in rows do
				assert(type(row) == "table" and type(row[1]) == "string" and type(row[2]) == "string",
					"Invalid dashboard metric")
				if name == "perf" then assert(type(row[3]) == "string", "Invalid performance percentage") end
			end
		end
		assert(type(value.dashboard.version) == "string", "Invalid PufferLib version")
		assert(#value.dashboard.stats == 7 and #value.dashboard.perf == 7
			and #value.dashboard.losses == 7 and #value.dashboard.util == 3
			and #value.dashboard.env <= 30, "Invalid dashboard row count")
	end
	return value
end

local function refresh(state: any, cx: BlockCx)
	local ok, result = pcall(function()
		if state.job and not state.snapshot and not tern.fs.exists(state.path) then return nil end
		local raw = tern.fs.read(state.path, 64 * 1024)
		if raw == state.raw then return nil end
		local snapshot = decode(raw)
		state.raw = raw
		return snapshot
	end)
	local previousError, previousStale = state.error, state.stale
	if not ok then
		state.error = tostring(result)
	elseif result then
		state.snapshot = result
		state.error = nil
		state.changed = tern.now()
	else
		state.error = nil
	end
	state.stale = state.snapshot ~= nil and state.snapshot.status == "running"
		and tern.now() - state.changed > 10000
	if (ok and result ~= nil) or state.error ~= previousError or state.stale ~= previousStale then cx:render() end
	local delay = if state.snapshot and (state.snapshot.status == "finished"
		or state.snapshot.status == "failed" or state.snapshot.status == "disconnected") then 3000 else 600
	state.timer = tern.timer(delay, function()
		if not state.closed then refresh(state, cx) end
	end)
end

tern.on("pane_exited", function(event)
	local state = blocks[event.pane]
	if state then
		state.closed = true
		if state.timer then state.timer:cancel() end
		blocks[event.pane] = nil
	end
end)

local function attach(state: any, cx: BlockCx)
	if not state.job then return end
	local job = tern.json.decode(state.job)
	assert(job.kind == "puffer-dashboard-job" and job.schema == 1 and job.output == state.path
		and type(job.host) == "string" and type(job.remote) == "string"
		and type(job.port) == "number" and job.port >= 1 and job.port <= 65535,
		"Invalid SSH dashboard job")
	state.observerError = nil
	state.observerRequest = (state.observerRequest or 0) + 1
	local request = state.observerRequest
	local argv = { "python3", tern.plugin.dir .. "/../../scripts/tern_dashboard.py",
		"watch", job.host, job.remote, state.path, "--port", tostring(job.port) }
	if job.identity then table.insert(argv, "--identity"); table.insert(argv, job.identity) end
	local ok, errorText = pcall(function()
		tern.process.run(argv, function(result)
			if result.status ~= 0 and not state.closed and request == state.observerRequest then
				state.observerError = if result.stderr ~= "" then result.stderr:sub(1, 600)
					else "Dashboard observer exited " .. tostring(result.status)
				cx:render()
			end
		end)
	end)
	if not ok then state.observerError = tostring(errorText) end
end

tern.block.define("dashboard", {
	init = function(cx, args, saved)
		local path = if saved then saved.path else args[1]
		assert(type(path) == "string" and path ~= "", "Choose a .pufferdash file")
		if path:sub(1, 1) ~= "/" then path = (cx.cwd or tern.plugin.dir) .. "/" .. path end
		local state = { path = path, changed = tern.now(), closed = false, stale = false }
		state.job = if saved then saved.job else args[2]
		blocks[cx.pane] = state
		attach(state, cx)
		refresh(state, cx)
		return state
	end,
	view = function(state, cx)
		local snapshot = state.snapshot
		local dashboard = if snapshot then snapshot.dashboard else nil
		local status = if snapshot then snapshot.status else "waiting"
		local errorText = state.error or state.observerError or (if snapshot then snapshot.error else nil)
		if state.stale and not errorText then status = "no updates (10s)" end
		local header = {
			text("PufferLib " .. (if dashboard then dashboard.version else ""), "strong accent", { key = "title", grow = 1 }),
			ui.node("col", {
				key = "fish-track", role = "puffer-dashboard.fish-track",
				grow = 1, basis = 0, min = { w = "3ch" }, max = { w = "18ch" },
			}, { text("🐡", nil, { key = "fish", role = "puffer-dashboard.fish", aria = "Pufferfish" }) }),
			ui.badge(if errorText then "error" else status,
				if errorText or status == "failed" then "error" elseif state.stale then "warning" elseif status == "finished" then "success" else "muted"),
		}
		local children = { ui.node("row", { key = "header", gap = "sm", wrap = true }, header) }
		if errorText then table.insert(children, text(tostring(errorText), "error", { key = "error" })) end
		if dashboard then
			local util = {}
			for _, row in dashboard.util do
				table.insert(util, text(row[1] .. " " .. row[2], "num muted", { key = row[1] }))
			end
			table.insert(children, ui.node("row", { key = "util", gap = "lg", wrap = true }, util))
			local groups = {
				metrics("Stats", dashboard.stats, "stats"),
				metrics("Performance", dashboard.perf, "perf", true),
				metrics("Losses", dashboard.losses, "losses"),
			}
			table.insert(children, ui.node(if cx.cols >= 80 then "row" else "col",
				{ key = "metrics", gap = "lg" }, groups))
			if #dashboard.env > 0 then
				local left, right = {}, {}
				for index, row in dashboard.env do table.insert(if index % 2 == 1 then left else right, row) end
				table.insert(children, ui.rule("Environment"))
				if cx.cols >= 60 then
					table.insert(children, ui.node("row", { key = "env", gap = "lg" }, {
						metrics("", left, "left"), metrics("", right, "right"),
					}))
				else
					table.insert(children, metrics("", dashboard.env, "env"))
				end
			end
		elseif not errorText then
			table.insert(children, text("Waiting for the trainer's first dashboard…", "muted", { key = "waiting" }))
		end
		return { main = ui.col({ ui.node("col", { key = "dashboard", gap = "md" }, children) }) }
	end,
	title = function(state)
		local dashboard = if state.snapshot then state.snapshot.dashboard else nil
		return "PufferLib" .. (if dashboard then " · " .. dashboard.stats[1][2] else " dashboard")
	end,
	event = function(state, event, cx)
		if event.ev == "action" and event.act == "attach" then attach(state, cx) end
	end,
	save = function(state) return { path = state.path, job = state.job } end,
})
