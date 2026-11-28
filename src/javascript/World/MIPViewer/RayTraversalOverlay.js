import { BufferGeometry, Group, Points, PointsMaterial, Vector2 } from 'three'
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import RayCapture from './RayCapture'

const chooseRay = 'Select ray, then click the viewport. Orbit to inspect the path from the side.'
const skipped = 1
const candidate = 2
const cell = 3
const rayColor = '#e8e3e2'
const skipColor = '#53c9f4'
const boxEdges = [[0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3],
    [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]]

function appendBlockBox(positions, lower, upper, blockSize, dimensions)
{
    const lo = lower.map(value => Math.max(0, value * blockSize - 0.5))
    const hi = upper.map((value, axis) => Math.min(dimensions[axis], (value + 1) * blockSize - 0.5))
    if (lo.some((value, axis) => value >= hi[axis])) return

    const corners = Array.from({ length: 8 }, (_, corner) => lo.map((value, axis) =>
        ((corner & (1 << axis) ? hi[axis] : value) / dimensions[axis]) - 0.5))
    for (const [a, b] of boxEdges) positions.push(...corners[a], ...corners[b])
}

function appendShadowedOutline(positions, event, ray, blockSize, dimensions, mapDimensions)
{
    const coords = Array.from(event.coords)
    if (coords.some((value, axis) => value < 0 || value >= mapDimensions[axis])) return

    const axis = ray.dominantAxis
    const signs = ray.signs.toArray()
    const remaining = coords.map((value, i) => signs[i] > 0 ? mapDimensions[i] - 1 - value : value)
    const layers = Math.min(event.detail, remaining[axis] + 1)
    if (layers < 1) return

    const [u, v] = [0, 1, 2].filter(i => i !== axis)
    // Work in unsigned offsets from the sampled block's near corner. Map them
    // back to the frozen octant and clip the half-voxel planes to the volume.
    const point = (offsets) => {
        const result = []
        for (const [offset, i] of [u, v, axis].entries())
        {
            const plane = coords[i] + Number(signs[i] < 0) + signs[i] * offsets[offset]
            const grid = Math.max(0, Math.min(dimensions[i], plane * blockSize - 0.5))
            result[i] = grid / dimensions[i] - 0.5
        }
        return result
    }
    const edge = (from, to) => {
        if (from.some((value, i) => value !== to[i])) positions.push(...point(from), ...point(to))
    }
    const cap = (width, height, depth) => {
        edge([0, 0, depth], [width, 0, depth])
        edge([width, 0, depth], [width, height, depth])
        edge([width, height, depth], [0, height, depth])
        edge([0, height, depth], [0, 0, depth])
    }

    // The extended directional pass searches transverse offsets up to the dominant step.
    // Radius r therefore proves a stepped region through layer r - 1 in the frozen octant.
    const maxWidth = remaining[u] + 1
    const maxHeight = remaining[v] + 1
    const lastGrowth = Math.max(remaining[u], remaining[v])
    cap(1, 1, 0)
    cap(Math.min(layers, maxWidth), Math.min(layers, maxHeight), layers)
    edge([0, 0, 0], [0, 0, layers])
    for (let layer = 0; layer < Math.min(layers, lastGrowth + 1); layer++)
    {
        const next = layer + 1
        const width = Math.min(next, maxWidth)
        const height = Math.min(next, maxHeight)
        // A corner runs continuously along the axis once its dimensions stop growing.
        if (layer < maxWidth) edge([width, 0, layer], [width, 0, width === maxWidth ? layers : next])
        if (layer < maxHeight) edge([0, height, layer], [0, height, height === maxHeight ? layers : next])
        edge([width, height, layer], [width, height, layer === lastGrowth ? layers : next])
        if (next === layers || layer === lastGrowth) break

        // Draw the exposed step's perimeter. The overlapping portions of the
        // two cross sections are coplanar and need no line between them.
        const wider = Math.min(next + 1, maxWidth)
        const taller = Math.min(next + 1, maxHeight)
        edge([width, 0, next], [wider, 0, next])
        edge([0, height, next], [0, taller, next])
        if (wider > width) edge([width, 0, next], [width, height, next])
        if (taller > height) edge([0, height, next], [width, height, next])
        edge([wider, wider === width ? height : 0, next], [wider, taller, next])
        edge([taller === height ? width : 0, taller, next], [wider, taller, next])
    }
}

function depthLabel(depth)
{
    return depth === null ? '—' : `${depth.toFixed(3)} mm`
}

function drawProfile(canvas, profile, ray)
{
    const context = canvas.getContext('2d')
    if (!context) return
    const { values, start, end } = profile
    const { width, height } = canvas
    const left = 42, right = width - 12, top = 18, bottom = height - 20
    const x = depth => left + (depth - start) / (end - start) * (right - left)
    const y = value => bottom - Math.max(0, Math.min(1, value)) * (bottom - top)
    context.clearRect(0, 0, width, height)
    context.font = '19px system-ui'
    context.textBaseline = 'middle'
    context.fillStyle = '#dfd7dd'
    for (const label of [0, 0.5, 1]) context.fillText(label, 3, y(label))

    context.save()
    context.beginPath()
    context.rect(left, top, right - left, bottom - top)
    context.clip()
    context.fillStyle = 'rgba(83, 201, 244, .25)'
    for (const event of ray.events)
    {
        if (event.type !== skipped) continue
        const a = x(ray.depthAt(event.start)), b = x(ray.depthAt(event.end))
        context.fillRect(Math.min(a, b), top, Math.abs(b - a), bottom - top)
    }
    context.strokeStyle = '#d9dfd7'
    context.lineWidth = 3
    context.beginPath()
    values.forEach((value, index) => {
        const px = left + index / (values.length - 1) * (right - left)
        context.lineTo(px, Math.max(top + 2, Math.min(bottom - 2, y(value))))
    })
    context.stroke()
    context.restore()

    context.strokeStyle = '#79717a'
    context.lineWidth = 1
    context.strokeRect(left, top, right - left, bottom - top)
    if (ray.winner)
    {
        context.fillStyle = '#ff88a1'
        context.strokeStyle = '#381f2b'
        context.lineWidth = 2
        context.beginPath()
        context.arc(Math.min(right, Math.max(left, x(ray.depth))), y(ray.peak), 7, 0, Math.PI * 2)
        context.fill()
        context.stroke()
    }
}

export default class RayTraversalOverlay
{
    constructor(experience)
    {
        this.experience = experience
        this.viewer = experience.world.viewer
        this.elements = experience.gui.elements
        this.capture = new RayCapture(this.viewer)
        this.group = new Group()
        this.group.visible = false
        this.viewer.mesh.add(this.group)
        const { canvas, abort } = experience
        const { 'select-ray': select, 'clear-ray': clear, 'toggle-ray-results': toggle } = this.elements
        const options = { signal: abort.signal }

        select.addEventListener('click', () => this.setSelecting(!this.selecting), options)
        clear.addEventListener('click', () => {
            this.clear()
            select.focus()
        }, options)
        toggle.addEventListener('click', () => this.setResultsExpanded(toggle.getAttribute('aria-expanded') === 'false'), options)
        canvas.addEventListener('pointerdown', event => {
            if (!this.selecting || !event.isPrimary || event.button !== 0 || this.experience.loading) return
            event.preventDefault()
            event.stopImmediatePropagation()
            this.select(event.clientX, event.clientY)
        }, { ...options, capture: true })
        canvas.addEventListener('keydown', event => {
            if (!this.selecting || event.key !== 'Enter' || this.experience.loading) return
            event.preventDefault()
            const rect = canvas.getBoundingClientRect()
            this.select(rect.left + rect.width / 2, rect.top + rect.height / 2)
        }, options)
        document.addEventListener('keydown', event => {
            if (event.key !== 'Escape' || event.defaultPrevented || !this.selecting) return
            event.preventDefault()
            this.setSelecting(false)
            select.focus()
        }, options)
        this.clear()
    }

    setSelecting(selecting)
    {
        if (selecting && this.experience.loading) return
        const select = this.elements['select-ray']
        this.selecting = selecting
        select.textContent = selecting ? 'Cancel selection' : 'Select ray'
        select.setAttribute('aria-pressed', String(selecting))
        this.experience.canvas.classList.toggle('ray-selecting', selecting)
        this.setStatus()
        if (selecting) this.experience.canvas.focus({ preventScroll: true })
    }

    setStatus()
    {
        this.elements['ray-inspection-status'].textContent = this.selecting ? 'Click the viewport or press Enter. Escape cancels.' : this.status
    }

    select(clientX, clientY)
    {
        const { canvas } = this.experience
        const bounds = canvas.getBoundingClientRect()
        const resolution = this.viewer.material.uniforms.u_transform.value.resolution
        const x = Math.min(resolution.x - 1, Math.max(0, Math.floor((clientX - bounds.left) * resolution.x / bounds.width)))
        const top = Math.min(resolution.y - 1, Math.max(0, Math.floor((clientY - bounds.top) * resolution.y / bounds.height)))
        this.selection = this.capture.freeze(new Vector2(x + 0.5, resolution.y - top - 0.5))
        this.setResultsExpanded(true)
        this.setSelecting(false)
        this.dirty = true
        this.experience.invalidate()
    }

    sync(recapture = false)
    {
        const enabled = this.experience.configs.rayInspectionVisible
        this.elements['ray-inspection'].hidden = !enabled
        this.elements['ray-results'].hidden = !enabled || this.result?.state !== 1
        this.group.visible = enabled
        if (!enabled && this.selecting) this.setSelecting(false)
        if (recapture && this.selection) this.dirty = true
    }

    setResultsExpanded(expanded)
    {
        const { 'ray-results': dock, 'ray-results-body': body, 'toggle-ray-results': toggle } = this.elements
        const label = expanded ? 'Collapse ray results' : 'Expand ray results'
        dock.classList.toggle('is-collapsed', !expanded)
        body.hidden = !expanded
        toggle.setAttribute('aria-expanded', String(expanded))
        toggle.setAttribute('aria-label', label)
        toggle.title = label
        toggle.textContent = expanded ? '▸' : '◂'
    }

    update()
    {
        if (!this.dirty || !this.group.visible || !this.selection || this.experience.loading) return
        this.dirty = false
        this.resetDisplay()
        this.elements['clear-ray'].disabled = false
        try
        {
            this.result = this.capture.capture(this.selection)
            if (this.result.state === 1)
            {
                this.draw(this.result)
                try
                {
                    this.showProfile(this.capture.profile(this.result))
                }
                catch (error)
                {
                    const message = this.elements['ray-profile-unavailable']
                    message.textContent = error.message || 'Could not sample the ray intensity profile.'
                    message.hidden = false
                }
            }
            else this.status = 'The selected ray misses the volume.'
        }
        catch (error)
        {
            this.resetDisplay()
            this.status = error.message || 'Could not inspect the selected ray.'
        }
        this.setStatus()
        this.sync()
    }

    draw(ray)
    {
        const { dimensions } = this.viewer.computes.volumeMap
        const local = position => position.divide(dimensions).addScalar(-0.5)
        const at = distance => local(ray.pointAt(distance))
        const endpoints = [at(ray.start), at(ray.end)]
        const span = endpoints.flatMap(point => point.toArray())
        const skips = [], shadowedOutlines = [], candidateBoxes = [], markers = []
        const skipIntersections = new Set()
        const visited = new Set()
        const blockSize = this.viewer.material.defines.BLOCK_SIZE
        const gridSize = dimensions.toArray()
        const mapDimensions = this.viewer.computes.distanceMap?.dimensions.toArray()
        for (const event of ray.events)
        {
            if (event.type === skipped)
            {
                if (event.end <= event.start) continue
                skips.push(...at(event.start), ...at(event.end))
                skipIntersections.add(event.start)
                skipIntersections.add(event.end)
                if (mapDimensions) appendShadowedOutline(shadowedOutlines, event, ray, blockSize, gridSize, mapDimensions)
            }
            else if (event.type === candidate)
            {
                const key = event.coords.join(',')
                if (visited.has(key) || event.end <= event.start) continue
                visited.add(key)
                appendBlockBox(candidateBoxes, event.coords, event.coords, blockSize, gridSize)
            }
            else
            {
                const distance = event.type === cell ? (event.start + event.end) / 2 : event.start
                markers.push(at(distance))
            }
        }

        this.addLines(shadowedOutlines, skipColor, 1.5, 3, 0.8)
        this.addLines(candidateBoxes, '#ffbd57', 1.4, 3)
        this.addLines(span, rayColor, 1.5, 4)
        this.addLines(skips, skipColor, 3, 5)
        this.addPoints(markers, rayColor, 3, 6)
        const intersections = Array.from(skipIntersections, at)
        this.addPoints(intersections, '#211d20', 8, 7)
        this.addPoints(intersections, skipColor, 5, 8)
        this.addPoints(endpoints, '#211d20', 11, 9)
        this.addPoints(endpoints, rayColor, 8, 10)
        if (ray.winner)
        {
            const winner = local(ray.winner.clone())
            this.addPoints([winner], '#371f2a', 14, 11)
            this.addPoints([winner], '#ff88a1', 10, 12)
        }

        const elements = this.elements
        elements['ray-peak'].textContent = ray.peak.toFixed(6)
        elements['ray-winner-dot'].hidden = !ray.winner
        elements['ray-depth'].textContent = depthLabel(ray.depth)
        elements['ray-cells'].textContent = ray.cells
        elements['ray-traces'].textContent = ray.traces
        elements['ray-blocks'].textContent = ray.blocks
        elements['ray-fetches'].textContent = ray.fetches
        elements['ray-skipped-blocks'].textContent = ray.skips
        elements['ray-candidate-count'].textContent = ray.blocks - ray.skips
        const notes = []
        if (!ray.winner) notes.push('No positive winner was found.')
        else if (ray.tied) notes.push('Equal maxima were found along this ray.')
        if (ray.events.length < ray.eventCount)
            notes.push(`Showing ${ray.events.length} of ${ray.eventCount} visits. MIP value and counts cover the full march.`)
        this.status = notes.join(' ')
    }

    addLines(positions, color, linewidth, order, opacity = 0.9)
    {
        if (!positions.length) return
        const geometry = new LineSegmentsGeometry().setPositions(positions)
        const material = new LineMaterial({ color, linewidth, transparent: true, opacity, depthTest: false, depthWrite: false })
        const lines = new LineSegments2(geometry, material)
        lines.renderOrder = order
        this.group.add(lines)
    }

    addPoints(positions, color, size, order)
    {
        if (!positions.length) return
        const material = new PointsMaterial({ color, size, sizeAttenuation: false, transparent: true, depthTest: false, depthWrite: false })
        material.onBeforeCompile = shader => {
            shader.fragmentShader = shader.fragmentShader.replace('#include <alphatest_fragment>', `
                float radius = length(gl_PointCoord - vec2(0.5));
                diffuseColor.a *= 1.0 - smoothstep(0.5 - fwidth(radius), 0.5, radius);
                #include <alphatest_fragment>
            `)
        }
        const points = new Points(new BufferGeometry().setFromPoints(positions), material)
        points.renderOrder = order
        this.group.add(points)
    }

    showProfile(profile)
    {
        const elements = this.elements
        drawProfile(elements['ray-profile'], profile, this.result)
        elements['profile-panel'].hidden = false
        elements['profile-start'].textContent = profile.start.toFixed(2)
        elements['profile-end'].textContent = profile.end.toFixed(2)
        this.profile = profile
    }

    resetDisplay()
    {
        for (const child of [...this.group.children])
        {
            child.geometry.dispose()
            child.material.dispose()
            this.group.remove(child)
        }
        this.result = null
        this.profile = null
        this.elements['profile-panel'].hidden = true
        this.elements['ray-profile-unavailable'].hidden = true
    }

    clear(replaceScan = false)
    {
        this.resetDisplay()
        this.selection = null
        this.dirty = false
        this.status = chooseRay
        this.elements['clear-ray'].disabled = true
        this.setSelecting(false)
        this.sync()
        if (replaceScan) this.capture.destroy()
        this.experience.invalidate()
    }

    destroy()
    {
        this.resetDisplay()
        this.capture.destroy()
        this.group.removeFromParent()
    }
}
