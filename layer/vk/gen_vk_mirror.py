"""Generates the object-mirroring code of the Vulkan shim from the Vulkan registry.

Outputs (next to this script):
* vk_mirror_types.inc : HandleType enum, handle_type<T>(), VkFns dispatch table and loader
* vk_mirror.inc       : pNext chain table, struct translators, command wrappers, name table
* vk_mirror_wrapped.txt : every command with a Vyr_ wrapper (read by gen_vk_exports.py)

Every core device-level command (first parameter VkDevice, VkQueue or
VkCommandBuffer, declared in vulkan_core.h) falls into one category:
  create  : output handle(s) -> created again on each member GPU, twins recorded
  destroy : vkDestroy*/vkFree* -> twins destroyed, maps erased
  mirror  : no output -> executed on GPU0, then on each member with translated arguments
  gpu0    : queries and anything that cannot be translated -> GPU0 only (no wrapper)
  custom  : hand-written in vk_mirror.cpp or vyr_vk.cpp
Run: python layer/vk/gen_vk_mirror.py
"""
import os
import re
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SDK = os.environ.get("VULKAN_SDK", r"C:\VulkanSDK\1.4.363.0")
CORE = open(os.path.join(SDK, "Include", "vulkan", "vulkan_core.h"), encoding="utf-8").read()
REG = ET.parse(os.path.join(SDK, "share", "vulkan", "registry", "vk.xml")).getroot()

SYNC_COMMANDS = {"vkGetSemaphoreCounterValue", "vkWaitSemaphores", "vkSignalSemaphore", "vkQueueSubmit2"}
SYNC_ALIASES = SYNC_COMMANDS | {
    "vkCmdSetEvent2", "vkCmdResetEvent2", "vkCmdWaitEvents2", "vkCmdPipelineBarrier2", "vkCmdWriteTimestamp2",
}
MEMORY_COMMANDS = {
    "vkMapMemory2", "vkUnmapMemory2", "vkGetBufferMemoryRequirements2", "vkGetImageMemoryRequirements2",
    "vkGetDeviceBufferMemoryRequirements", "vkGetDeviceImageMemoryRequirements",
}
RESOURCE_ALIASES = {
    "vkBindBufferMemory2", "vkBindImageMemory2", "vkCreateDescriptorUpdateTemplate",
    "vkDestroyDescriptorUpdateTemplate", "vkUpdateDescriptorSetWithTemplate", "vkCmdPushDescriptorSet",
    "vkCmdPushDescriptorSetWithTemplate", "vkCmdPushDescriptorSet2", "vkCmdPushDescriptorSetWithTemplate2",
    "vkCmdBindDescriptorSets2", "vkCmdPushConstants2", "vkCreateSamplerYcbcrConversion",
    "vkDestroySamplerYcbcrConversion", "vkCreateRenderPass2", "vkCmdBeginRenderPass2", "vkCmdEndRenderPass2",
    "vkCmdNextSubpass2", "vkCmdBeginRendering", "vkCmdEndRendering", "vkCmdCopyBuffer2", "vkCmdCopyImage2",
    "vkCmdBlitImage2", "vkCmdCopyBufferToImage2", "vkCmdCopyImageToBuffer2", "vkCmdResolveImage2",
}
ALIASES = SYNC_ALIASES | MEMORY_COMMANDS | RESOURCE_ALIASES
# Single-output operations with a matching destroy command can publish all
# handles together and unwind successfully created objects on failure.
GROUP_CREATE = {
    "vkCreateFence", "vkCreateEvent", "vkCreateSemaphore", "vkCreateCommandPool", "vkCreateQueryPool",
    "vkCreateBuffer", "vkCreateImage", "vkCreateBufferView", "vkCreateImageView", "vkCreateShaderModule",
    "vkCreatePipelineCache", "vkCreatePipelineLayout", "vkCreateSampler", "vkCreateDescriptorSetLayout",
    "vkCreateFramebuffer", "vkCreateRenderPass", "vkCreateRenderPass2",
    "vkCreateSamplerYcbcrConversion", "vkCreateDescriptorUpdateTemplate",
}
SYNC_RESULTS = {
    "vkQueueWaitIdle", "vkDeviceWaitIdle", "vkResetFences", "vkSetEvent", "vkResetEvent",
    "vkBeginCommandBuffer", "vkEndCommandBuffer", "vkResetCommandBuffer", "vkResetCommandPool",
    "vkBindBufferMemory", "vkBindImageMemory", "vkBindBufferMemory2", "vkBindImageMemory2",
    "vkBindBufferMemory2KHR", "vkBindImageMemory2KHR",
}
CUSTOM = SYNC_COMMANDS | MEMORY_COMMANDS | {name + "KHR" for name in SYNC_COMMANDS | MEMORY_COMMANDS} | {
    "vkGetEventStatus", "vkAllocateCommandBuffers", "vkAllocateMemory", "vkAllocateDescriptorSets",
    "vkFreeDescriptorSets", "vkResetDescriptorPool", "vkCreateDescriptorPool",
    "vkCreateGraphicsPipelines", "vkCreateComputePipelines",
    "vkDestroyDevice", "vkGetDeviceQueue", "vkGetDeviceQueue2", "vkQueueSubmit", "vkQueueBindSparse",
    "vkWaitForFences", "vkGetFenceStatus", "vkMapMemory", "vkUnmapMemory",
    "vkFlushMappedMemoryRanges", "vkInvalidateMappedMemoryRanges", "vkFreeMemory",
    "vkGetBufferMemoryRequirements", "vkGetImageMemoryRequirements",
    "vkCreateSwapchainKHR", "vkDestroySwapchainKHR", "vkGetSwapchainImagesKHR", "vkAcquireNextImageKHR",
    "vkAcquireNextImage2KHR", "vkQueuePresentKHR",
}
# Structs whose members the generator cannot translate safely (pointers that
# are valid only for some descriptor types, GPU-specific data).
CUSTOM_STRUCTS = {"VkWriteDescriptorSet", "VkPipelineCacheCreateInfo", "VkDescriptorUpdateTemplateCreateInfo",
                  "VkPushDescriptorSetWithTemplateInfo"}
QF_NAMES = {"queueFamilyIndex", "srcQueueFamilyIndex", "dstQueueFamilyIndex"}
TRANSITION_LAYOUTS = {"oldLayout", "newLayout", "initialLayout", "finalLayout"}
ADDRESS_TYPES = {"VkDeviceAddress", "VkDeviceOrHostAddressKHR", "VkDeviceOrHostAddressConstKHR",
                 "VkStridedDeviceAddressRegionKHR", "VkDeviceOrHostAddressConstAMDX"}


def text_of(e):
    return "".join(e.itertext())


class Member:
    def __init__(self, e):
        self.type = e.find("type").text
        self.name = e.find("name").text
        full = text_of(e)
        self.const = full.strip().startswith("const")
        te = e.find("type")
        decl = (e.text or "") + (te.text or "") + (te.tail or "")  # text before <name>
        self.ptr = decl.count("*")
        m = re.search(re.escape(self.name) + r"\s*\[([^\]]+)\]", full)
        self.array = m.group(1) if m else None
        self.len = e.get("len") or e.get("altlen")
        if e.get("altlen") and e.get("len") and "latexmath" in e.get("len"):
            self.len = e.get("altlen")
        self.noauto = e.get("noautovalidity") == "true"
        self.values = e.get("values")
        self.optional = e.get("optional")


handles = {}  # name -> dispatchable?
handle_alias = {}
structs = {}
unions = set()
struct_alias = {}
for t in REG.iter("type"):
    cat = t.get("category")
    if cat == "handle":
        if t.get("alias"):
            handle_alias[t.get("name")] = t.get("alias")
            continue
        handles[t.find("name").text] = t.find("type").text == "VK_DEFINE_HANDLE"
    elif cat in ("struct", "union"):
        n = t.get("name")
        if t.get("alias"):
            struct_alias[n] = t.get("alias")
            continue
        if cat == "union":
            unions.add(n)
        structs[n] = [Member(m) for m in t.findall("member") if "vulkan" in (m.get("api") or "vulkan").split(",")]


def canon(t):
    return handle_alias.get(t, struct_alias.get(t, t))


def in_core(name):
    return re.search(r"\}\s*%s;" % re.escape(name), CORE) is not None


nd_handles = sorted(h for h, disp in handles.items()
                    if not disp and "VK_DEFINE_NON_DISPATCHABLE_HANDLE(%s)" % h in CORE)
DISPATCH = {"VkCommandBuffer", "VkQueue", "VkDevice", "VkPhysicalDevice"}


def is_handle(t):
    t = canon(t)
    return t in nd_handles or t in DISPATCH


memo = {}


def needs(s, stack=()):
    """True when struct s has members to translate (handles, queue family or
    memory type indices), directly or through nested structs."""
    s = canon(s)
    if s in memo:
        return memo[s]
    if s in stack or s not in structs:
        return False
    r = False
    for m in structs[s]:
        t = canon(m.type)
        if t == "VkImageLayout" and m.name in TRANSITION_LAYOUTS:
            r = True
            break
        if is_handle(t) or m.name in QF_NAMES or m.name in ("pQueueFamilyIndices", "memoryTypeIndex"):
            r = True
        elif t in structs and needs(t, stack + (s,)):
            r = True
    memo[s] = r
    return r


def has_stype(s):
    ms = structs.get(canon(s), [])
    return bool(ms) and ms[0].name == "sType" and ms[0].values


def has_address(s, stack=()):
    s = canon(s)
    if s in stack or s not in structs:
        return False
    for m in structs[s]:
        t = canon(m.type)
        if t in ADDRESS_TYPES or (t in structs and has_address(t, stack + (s,))):
            return True
    return False


core_structs = [s for s in structs if in_core(s) and s not in unions]
xlate_structs = [s for s in core_structs if (has_stype(s) or needs(s)) and not any(
    canon(m.type) in unions and needs(canon(m.type)) for m in structs[s])]
xlate_set = set(xlate_structs)
warnings = []


def len_expr(lenattr, prefix):
    """C++ count expression for a len attribute, or None when not expressible."""
    if not lenattr:
        return "1"
    l = lenattr.split(",")[0]
    if l == "null-terminated" or "latexmath" in l:
        return None
    if re.fullmatch(r"[A-Za-z_]\w*", l):
        return prefix + l
    if re.fullmatch(r"[A-Za-z_]\w*->[A-Za-z_]\w*", l):
        return prefix + l if prefix else l
    return None


def emit_member(s, m):
    t = canon(m.type)
    d = "d." + m.name
    if m.name == "pNext":
        return "  set_next(%s, c.chain(%s));" % (d, d)
    if m.name == "sType":
        return None
    if m.ptr == 0:
        if m.name == "basePipelineHandle" and s in ("VkGraphicsPipelineCreateInfo", "VkComputePipelineCreateInfo"):
            return "  d.basePipelineHandle = is_derivative(d) ? c.h(d.basePipelineHandle) : VK_NULL_HANDLE;"
        if t == "VkImageLayout" and m.name in TRANSITION_LAYOUTS:
            return "  %s = c.layout(%s);" % (d, d)
        if is_handle(t):
            if m.array:
                return "  for (size_t i = 0; i < %s; ++i) %s[i] = c.h(%s[i]);" % (m.array, d, d)
            return "  %s = c.h(%s);" % (d, d)
        if m.name in QF_NAMES and t == "uint32_t":
            return "  %s = c.qf(%s);" % (d, d)
        if m.name == "memoryTypeIndex" and t == "uint32_t":
            return "  %s = c.mt(%s);" % (d, d)
        if t in xlate_set and needs(t):
            if m.array:
                return "  for (size_t i = 0; i < %s; ++i) xe_%s(c, %s[i]);" % (m.array, t, d)
            return "  xe_%s(c, %s);" % (t, d)
        return None
    if m.ptr == 1 and m.const:
        cnt = len_expr(m.len, "d.")
        if m.name == "pQueueFamilyIndices" and any(x.name == "sharingMode" for x in structs[s]):
            return "  c.sharing(d.sharingMode, d.queueFamilyIndexCount, d.pQueueFamilyIndices);"
        if is_handle(t) or m.name == "pQueueFamilyIndices" or (t in xlate_set and (needs(t) or has_stype(t))):
            cond = None
            if m.noauto and cnt is not None:
                if s == "VkDescriptorSetLayoutBinding" and m.name == "pImmutableSamplers":
                    cond = ("d.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || "
                            "d.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER")
                elif s == "VkFramebufferCreateInfo" and m.name == "pAttachments":
                    cond = "!(d.flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT)"
                elif is_handle(t) or needs(t):
                    cond = "true"  # translated when present
            if cond:
                if is_handle(t):
                    call = "c.harr(%s, %s)" % (d, cnt)
                else:
                    call = "x_%s(c, %s, %s)" % (t, d, cnt)
                return "  if (%s) %s = %s;" % (cond, d, call)
            if m.noauto or cnt is None:
                warnings.append("%s.%s: not translated (noautovalidity or len %s)" % (s, m.name, m.len))
                return None
            if m.name == "pQueueFamilyIndices":
                return "  %s = c.qfarr(%s, %s);" % (d, d, cnt)
            if is_handle(t):
                return "  %s = c.harr(%s, %s);" % (d, d, cnt)
            return "  %s = x_%s(c, %s, %s);" % (d, t, d, cnt)
    return None


out = []
out.append("// Generated by gen_vk_mirror.py from vk.xml. Do not edit.\n")
for s in xlate_structs:
    out.append("static void xe_%s(Ctx& c, %s& d);\n" % (s, s))
for s in xlate_structs:
    out.append("static const %s* x_%s(Ctx& c, const %s* s, uint64_t n) {\n"
               "  if (!s || !n) return s;\n"
               "  %s* o = c.alloc<%s>(n);\n"
               "  memcpy(o, s, sizeof(%s) * size_t(n));\n"
               "  for (uint64_t i = 0; i < n; ++i) xe_%s(c, o[i]);\n"
               "  return o;\n}\n" % (s, s, s, s, s, s, s))
for s in xlate_structs:
    body = []
    for m in structs[s]:
        line = emit_member(s, m)
        if line:
            body.append(line)
    if s in CUSTOM_STRUCTS:
        body = [l for l in body if "pNext" in l] + ["  custom_%s(c, d);" % s]
    out.append("static void xe_%s(Ctx& c, %s& d) {\n%s%s}\n" % (
        s, s, "  (void)c;\n  (void)d;\n" if not body else "", "\n".join(body) + ("\n" if body else "")))

# pNext chain table: every core struct with an sType.
out.append("struct ChainEntry {\n  VkStructureType stype;\n  size_t size;\n  void (*xe)(Ctx&, void*);\n};\n")
out.append("static const ChainEntry kChain[] = {\n")
for s in xlate_structs:
    if has_stype(s):
        out.append("  {%s, sizeof(%s), [](Ctx& c, void* p) { xe_%s(c, *static_cast<%s*>(p)); }},\n" % (
            structs[s][0].values, s, s, s))
out.append("};\n")

# ---------------------------------------------------------------------------
commands = []
for c in REG.find("commands"):
    if c.get("alias"):
        continue
    if c.get("api") and "vulkan" not in c.get("api").split(","):
        continue
    proto = c.find("proto")
    name = proto.find("name").text
    if ("PFN_%s)" % name) not in CORE:
        continue
    params = [Member(p) for p in c.findall("param") if "vulkan" in (p.get("api") or "vulkan").split(",")]
    if params[0].type not in ("VkDevice", "VkQueue", "VkCommandBuffer") or name == "vkGetDeviceProcAddr":
        continue
    commands.append((name, proto.find("type").text, params))

# Extension-only callers may only use the KHR entry points. Give the
# aliases their own dispatch and fallback slots.
for c in REG.find("commands"):
    if c.get("alias") in ALIASES and c.get("name") == c.get("alias") + "KHR":
        _, ret, params = next(cmd for cmd in commands if cmd[0] == c.get("alias"))
        commands.append((c.get("name"), ret, params))


def decl(p):
    t = p.type
    s = ("const " if p.const else "") + t + "*" * p.ptr + " " + p.name
    if p.array:
        s = ("const " if p.const else "") + t + " " + p.name + "[" + p.array + "]"
    return s


def categorize(name, ret, params):
    if name in CUSTOM:
        return "custom"
    # Only the primary owns WSI objects. Offscreen images on the other
    # members have no swapchain handle for presentation or display controls.
    if any(canon(p.type) in ("VkSwapchainKHR", "VkReleaseSwapchainImagesInfoKHR") for p in params):
        return "gpu0"
    last = params[-1]
    if any(canon(p.type) in ADDRESS_TYPES or (canon(p.type) in structs and has_address(p.type)) for p in params):
        return "gpu0"
    if any(p.name == "objectHandle" for p in params):
        return "gpu0"
    if ret not in ("void", "VkResult"):
        return "gpu0"
    if (name.startswith("vkCreate") or name.startswith("vkAllocate")) and last.ptr == 1 and not last.const and is_handle(last.type):
        return "create"
    if name.startswith("vkGet") or name.startswith("vkEnumerate"):
        return "gpu0"
    for p in params:
        if p.ptr and not p.const and p.type != "void":
            return "gpu0"
        if p.ptr and not p.const:
            return "gpu0"
    if name.startswith("vkDestroy") or name.startswith("vkFree"):
        return "destroy"
    return "mirror"


def arg_expr(p, params):
    t = canon(p.type)
    if p.ptr == 0 and not p.array:
        if is_handle(t):
            return "c.h(%s)" % p.name
        if p.name in QF_NAMES and t == "uint32_t":
            return "c.qf(%s)" % p.name
        return p.name
    if p.ptr == 1 and p.const:
        cnt = len_expr(p.len, "")
        if is_handle(t):
            if cnt is None:
                return None
            return "c.harr(%s, %s)" % (p.name, cnt)
        if p.name == "pQueueFamilyIndices":
            return "c.qfarr(%s, %s)" % (p.name, cnt)
        if t in xlate_set and (needs(t) or has_stype(t)):
            if cnt is None:
                return None
            return "x_%s(c, %s, %s)" % (t, p.name, cnt)
    return p.name


wrapped = []
fns = []
cat_count = {}
for idx, (name, ret, params) in enumerate(commands):
    fns.append(name)
    cat = categorize(name, ret, params)
    args = [arg_expr(p, params) for p in params]
    if cat in ("mirror", "create", "destroy") and any(a is None for a in args):
        warnings.append("%s: argument not translatable -> gpu0" % name)
        cat = "gpu0"
    cat_count[cat] = cat_count.get(cat, 0) + 1
    if cat == "gpu0":
        continue
    wrapped.append((name, idx))
    if cat == "custom":
        out.append("extern \"C\" VKAPI_ATTR %s VKAPI_CALL Vyr_%s(%s);\n" % (ret, name, ", ".join(decl(p) for p in params)))
        continue
    sig = ", ".join(decl(p) for p in params)
    names = ", ".join(p.name for p in params)
    first = params[0].name
    base = name[:-3] if name.endswith("KHR") and name[:-3] in ALIASES else name
    is_void = ret == "void"
    w = ["extern \"C\" VKAPI_ATTR %s VKAPI_CALL Vyr_%s(%s) {" % (ret, name, sig),
         "  Dev* d = dev_of(%s);" % first,
         "  if (!d) return reinterpret_cast<PFN_%s>(g_fallback[%d])(%s);" % (name, idx, names)]
    if base in GROUP_CREATE:
        assert cat == "create" and len(params) == 4 and not params[-1].len
        destroy = "vkDestroy" + params[-1].type[2:]
        if name.endswith("KHR") and base != "vkCreateRenderPass2":
            destroy += "KHR"
        assert any(cmd[0] == destroy for cmd in commands)
        w.append("  return create_group(d, %s, %s, %s," % tuple(p.name for p in params[1:]))
        w.append("                      &VkFns::%s, &VkFns::%s, x_%s);" % (name, destroy, params[1].type))
        w.append("}")
    elif cat == "destroy":
        obj_type = None
        for p in params[1:]:
            if is_handle(p.type) and p.type not in DISPATCH or p.type == "VkCommandBuffer":
                obj_type = p
        w.append("  if (d->mirror) {")
        w.append("    ArenaScope as;")
        w.append("    for (int g = 1; g < d->n; ++g) {")
        w.append("      Ctx c{d, g, &arena()};")
        w.append("      d->fn[g].%s(%s);" % (name, ", ".join(args)))
        w.append("    }")
        if obj_type is not None:
            cnt = len_expr(obj_type.len, "") if obj_type.ptr else None
            if obj_type.type == "VkCommandBuffer":
                w.append("    d->forget(commandPool, commandBufferCount, pCommandBuffers);")
            elif obj_type.ptr:
                w.append("    for (uint64_t i = 0; i < %s; ++i) d->erase(HT_%s, reinterpret_cast<uint64_t>(%s[i]));" % (
                    cnt or "1", canon(obj_type.type), obj_type.name))
            else:
                w.append("    d->erase(HT_%s, reinterpret_cast<uint64_t>(%s));" % (canon(obj_type.type), obj_type.name))
        if name in ("vkDestroyDescriptorPool", "vkDestroyCommandPool"):
            w.append("    d->forget(%s);" % obj_type.name)
        if base == "vkDestroyDescriptorUpdateTemplate":
            w.append("    std::lock_guard lk(d->mem_mu);")
            w.append("    d->templates.erase(descriptorUpdateTemplate);")
        w.append("  }")
        w.append("  %sd->fn[0].%s(%s);" % ("" if is_void else "return ", name, names))
        w.append("}")
    elif cat == "mirror":
        if base in ("vkUpdateDescriptorSetWithTemplate", "vkCmdPushDescriptorSetWithTemplate"):
            args[-1] = "translate_template_data(c, descriptorUpdateTemplate, pData)"
        if is_void:
            w.append("  d->fn[0].%s(%s);" % (name, names))
            w.append("  if (!d->mirror) return;")
        else:
            w.append("  VkResult r = d->fn[0].%s(%s);" % (name, names))
            w.append("  if (r < 0 || !d->mirror) return r;")
        w.append("  ArenaScope as;")
        w.append("  for (int g = 1; g < d->n; ++g) {")
        w.append("    Ctx c{d, g, &arena()};")
        if params[0].type == "VkQueue":
            w.append("    VkQueue member_queue = %s;" % args[0])
            if not is_void:
                w.append("    if (!member_queue) return VK_ERROR_DEVICE_LOST;")
            else:
                w.append("    if (!member_queue) { vlog(\"%s: missing member queue\"); return; }" % name)
            w.append("    auto lock = d->lock_queue(g, member_queue);")
            args[0] = "member_queue"
        elif name == "vkDeviceWaitIdle":
            w.append("    std::lock_guard lock(d->acquire_mu[g]);")
        if is_void:
            w.append("    d->fn[g].%s(%s);" % (name, ", ".join(args)))
        else:
            w.append("    VkResult rg = d->fn[g].%s(%s);" % (name, ", ".join(args)))
            w.append("    if (rg < 0) vlog(\"%s failed on GPU%%d: %%d\", g, rg);" % name)
            if name in SYNC_RESULTS:
                w.append("    if (rg != VK_SUCCESS) return rg;")
        w.append("  }")
        if not is_void:
            w.append("  return r;")
        w.append("}")
    elif cat == "create":
        out_p = params[-1]
        cnt = len_expr(out_p.len, "") if out_p.len else "1"
        args_g = args[:-1] + ["tmp"]
        w.append("  VkResult r = d->fn[0].%s(%s);" % (name, names))
        w.append("  if (r < 0 || !d->mirror) return r;")
        w.append("  ArenaScope as;")
        w.append("  const uint64_t n = %s;" % cnt)
        w.append("  for (int g = 1; g < d->n; ++g) {")
        w.append("    Ctx c{d, g, &arena()};")
        w.append("    %s* tmp = c.alloc<%s>(n);" % (out_p.type, out_p.type))
        w.append("    memset(tmp, 0, sizeof(%s) * size_t(n));" % out_p.type)
        w.append("    VkResult rg = d->fn[g].%s(%s);" % (name, ", ".join(args_g)))
        w.append("    if (rg < 0) vlog(\"%s failed on GPU%%d: %%d\", g, rg);" % name)
        w.append("    for (uint64_t i = 0; i < n; ++i)")
        if canon(out_p.type) in DISPATCH:
            w.append("      if (%s[i] && tmp[i]) d->dput(g, %s[i], tmp[i]);" % (out_p.name, out_p.name))
        else:
            w.append("      if (%s[i] && tmp[i]) d->put(HT_%s, g, reinterpret_cast<uint64_t>(%s[i]), "
                     "reinterpret_cast<uint64_t>(tmp[i]));" % (out_p.name, canon(out_p.type), out_p.name))
        w.append("  }")
        w.append("  return r;")
        w.append("}")
    out.append("\n".join(w) + "\n")

# Dispatch-table glue and the name table.
out.append("struct WrappedFn {\n  const char* name;\n  int index;\n  PFN_vkVoidFunction fn;\n};\n")
out.append("static const WrappedFn kWrapped[] = {\n")
for name, idx in wrapped:
    out.append("  {\"%s\", %d, reinterpret_cast<PFN_vkVoidFunction>(&Vyr_%s)},\n" % (name, idx, name))
out.append("};\n")

unsafe = {n for n, r, p in commands if categorize(n, r, p) == "gpu0" and re.match(r"vk(Cmd|Create|Build|Copy|Write|Convert)", n)}
# A latency sleep asynchronously signals a timeline semaphore on the
# presentation device. There is no matching operation on an offscreen GPU.
unsafe.add("vkLatencySleepNV")
hidden = set()
for ext in REG.find("extensions"):
    for req in ext.findall("require"):
        for c in req.findall("command"):
            if c.get("name") in unsafe:
                hidden.add(ext.get("name"))
types = ["// Generated by gen_vk_mirror.py from vk.xml. Do not edit.\n", "enum HandleType : int {\n"]
for h in nd_handles:
    types.append("  HT_%s,\n" % h)
types.append("  kHandleTypes\n};\ntemplate <class T>\nconstexpr HandleType handle_type();\n")
for h in nd_handles:
    types.append("template <>\nconstexpr HandleType handle_type<%s>() { return HT_%s; }\n" % (h, h))
types.append("constexpr int kCommands = %d;\n" % len(commands))
types.append("// Extensions requiring commands that cannot be mirrored safely.\n")
types.append("inline const char* const kHiddenExtensions[] = {\n%s};\n" % "".join("  \"%s\",\n" % e for e in sorted(hidden)))
types.append("extern const char* const kCommandNames[kCommands];\n")
types.append("struct VkFns {\n")
for name in fns:
    types.append("  PFN_%s %s;\n" % (name, name))
types.append("};\n")
types.append("inline void load_fns(VkFns& f, PFN_vkGetDeviceProcAddr gdpa, VkDevice d) {\n")
for name in fns:
    types.append("  f.%s = reinterpret_cast<PFN_%s>(gdpa(d, \"%s\"));\n" % (name, name, name))
types.append("}\n")

names_inc = ["// Generated by gen_vk_mirror.py\n"] + ["\"%s\",\n" % n for n in fns]

with open(os.path.join(HERE, "vk_mirror.inc"), "w", newline="\n") as f:
    f.write("".join(out))
with open(os.path.join(HERE, "vk_mirror_types.inc"), "w", newline="\n") as f:
    f.write("".join(types))
with open(os.path.join(HERE, "vk_mirror_names.inc"), "w", newline="\n") as f:
    f.write("".join(names_inc))
with open(os.path.join(HERE, "vk_mirror_wrapped.txt"), "w", newline="\n") as f:
    f.write("".join(n + "\n" for n, _ in wrapped))

print("commands %d %s; struct translators %d; handle types %d" % (len(commands), cat_count, len(xlate_structs),
                                                                  len(nd_handles)))
for w_ in warnings:
    print("note:", w_)
