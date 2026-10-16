--!strict
-- Routing preserves the file's host: remote paths never get read on the Mac.
tern.route.open(function(request, _cx)
	if request.path:sub(-11) == ".pufferdash" then
		return { block = "puffer-dashboard.dashboard", args = { request.path } }
	end
	return nil
end)

tern.command({
	id = "open",
	title = "Browse PufferLib dashboards…",
	run = function(cx)
		-- Quick Open omits gitignored training artifacts. The Files browser
		-- includes them and routes opens on the file's actual host.
		cx:command("focus_files")
	end,
})

local watched: { [string]: number } = {}
tern.command({
	id = "watch",
	title = "Watch current PufferLib training",
	run = function(cx)
		local job = tern.json.decode(tern.fs.read(tern.plugin.dir .. "/../../build/vast/dashboard.json", 8192))
		assert(job.kind == "puffer-dashboard-job" and job.schema == 1
			and type(job.output) == "string", "No current PufferLib dashboard job is configured")
		local existing = watched[job.output]
		if existing and cx.session:pane(existing) then
			cx.session:event(existing, { ev = "action", id = "main.dashboard", act = "attach" })
			cx.layout:focus(existing)
			return
		end
		local pane = cx:new_block("puffer-dashboard.dashboard", { job.output, tern.json.encode(job) }, "beside")
		if pane then
			watched[job.output] = pane
		else
			cx:toast("error", "PufferLib dashboard is not ready on this host; use a local Tern tab")
		end
	end,
})
