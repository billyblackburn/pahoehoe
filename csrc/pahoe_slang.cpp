/*
 * pahoe_slang.cpp — In-process Slang compiler + reflection bridge (libslang-compiler.so).
 *
 * Keeps a persistent slang::IGlobalSession alive so hot-reloading a shader in a
 * Jupyter notebook takes milliseconds without spawning slangc subprocesses.
 */
#include "pahoe_slang.h"

#include <slang-com-ptr.h>
#include <slang.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::mutex g_slang_mutex;
Slang::ComPtr<slang::IGlobalSession> g_global_session;

slang::IGlobalSession *get_global_session() {
    if (!g_global_session) {
        if (SLANG_FAILED(slang::createGlobalSession(g_global_session.writeRef()))) {
            return nullptr;
        }
    }
    return g_global_session.get();
}

char *dup_cstr(const std::string &s) {
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) {
        std::memcpy(p, s.c_str(), s.size() + 1);
    }
    return p;
}

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

std::string scalar_type_name(slang::TypeReflection::ScalarType st) {
    using ST = slang::TypeReflection::ScalarType;
    switch (st) {
        case ST::Float32: return "float32";
        case ST::Float64: return "float64";
        case ST::Float16: return "float16";
        case ST::Int32: return "int32";
        case ST::UInt32: return "uint32";
        case ST::Int64: return "int64";
        case ST::UInt64: return "uint64";
        case ST::Int16: return "int16";
        case ST::UInt16: return "uint16";
        case ST::Int8: return "int8";
        case ST::UInt8: return "uint8";
        case ST::Bool: return "bool";
        default: return "unknown";
    }
}

std::string reflect_to_json(slang::ProgramLayout *layout, const char *entry_name) {
    std::ostringstream os;
    os << "{";

    // Entry point threadgroup size
    SlangUInt tg[3] = {1, 1, 1};
    if (layout) {
        auto *ep = layout->findEntryPointByName(entry_name);
        if (!ep && layout->getEntryPointCount() > 0) {
            ep = layout->getEntryPointByIndex(0);
        }
        if (ep) {
            ep->getComputeThreadGroupSize(3, tg);
        }
    }
    os << "\"entry\":\"" << json_escape(entry_name ? entry_name : "main") << "\","
       << "\"threadgroup\":[" << tg[0] << "," << tg[1] << "," << tg[2] << "],";

    struct BufInfo {
        std::string name;
        unsigned binding;
        unsigned set;
        bool writable;
    };
    struct PushField {
        std::string name;
        std::string dtype;
        unsigned count;
        size_t offset;
        size_t size;
    };

    std::vector<BufInfo> buffers;
    std::vector<PushField> push_fields;
    size_t push_bytes = 0;

    if (layout) {
        unsigned pcount = layout->getParameterCount();
        for (unsigned i = 0; i < pcount; ++i) {
            auto *param = layout->getParameterByIndex(i);
            if (!param) continue;
            auto *tlayout = param->getTypeLayout();
            if (!tlayout) continue;
            auto cat = param->getCategory();
            const char *pname = param->getName();

            if (cat == slang::ParameterCategory::PushConstantBuffer) {
                auto *elem = tlayout->getElementTypeLayout();
                if (elem) {
                    push_bytes = elem->getSize(slang::ParameterCategory::Uniform);
                    unsigned fcount = elem->getFieldCount();
                    for (unsigned f = 0; f < fcount; ++f) {
                        auto *fld = elem->getFieldByIndex(f);
                        if (!fld) continue;
                        auto *ft = fld->getTypeLayout();
                        auto *ftype = ft ? ft->getType() : nullptr;
                        PushField pf;
                        pf.name = fld->getName() ? fld->getName() : "";
                        pf.offset = fld->getOffset(slang::ParameterCategory::Uniform);
                        pf.size = ft ? ft->getSize(slang::ParameterCategory::Uniform) : 0;
                        pf.count = 1;
                        pf.dtype = "unknown";
                        if (ftype) {
                            auto kind = ftype->getKind();
                            if (kind == slang::TypeReflection::Kind::Scalar) {
                                pf.dtype = scalar_type_name(ftype->getScalarType());
                            } else if (kind == slang::TypeReflection::Kind::Vector) {
                                pf.dtype = scalar_type_name(ftype->getScalarType());
                                pf.count = static_cast<unsigned>(ftype->getElementCount());
                            }
                        }
                        push_fields.push_back(pf);
                    }
                }
            } else if (
                cat == slang::ParameterCategory::DescriptorTableSlot ||
                cat == slang::ParameterCategory::ShaderResource ||
                cat == slang::ParameterCategory::UnorderedAccess
            ) {
                BufInfo bi;
                bi.name = pname ? pname : ("buf" + std::to_string(i));
                bi.binding = param->getBindingIndex();
                bi.set = param->getBindingSpace();
                bi.writable = false;
                auto *t = tlayout->getType();
                if (t) {
                    auto access = t->getResourceAccess();
                    bi.writable = (access == SLANG_RESOURCE_ACCESS_READ_WRITE || access == SLANG_RESOURCE_ACCESS_WRITE);
                }
                buffers.push_back(bi);
            }
        }
    }

    os << "\"buffers\":[";
    for (size_t i = 0; i < buffers.size(); ++i) {
        if (i) os << ",";
        os << "{\"name\":\"" << json_escape(buffers[i].name) << "\","
           << "\"binding\":" << buffers[i].binding << ","
           << "\"set\":" << buffers[i].set << ","
           << "\"writable\":" << (buffers[i].writable ? "true" : "false") << "}";
    }
    os << "],\"push_bytes\":" << push_bytes << ",\"push_fields\":[";
    for (size_t i = 0; i < push_fields.size(); ++i) {
        if (i) os << ",";
        os << "{\"name\":\"" << json_escape(push_fields[i].name) << "\","
           << "\"dtype\":\"" << json_escape(push_fields[i].dtype) << "\","
           << "\"count\":" << push_fields[i].count << ","
           << "\"offset\":" << push_fields[i].offset << ","
           << "\"size\":" << push_fields[i].size << "}";
    }
    os << "]}";
    return os.str();
}

void append_diag(std::string &dst, slang::IBlob *blob) {
    if (!blob || blob->getBufferSize() == 0) return;
    if (!dst.empty() && dst.back() != '\n') dst += '\n';
    dst.append(static_cast<const char *>(blob->getBufferPointer()), blob->getBufferSize());
}

} // namespace

extern "C" PahoeSlangOutput *pahoe_slang_compile_source(
    const char *module_name,
    const char *source_code,
    const char *entry_name,
    const char *const *search_paths,
    uint32_t num_search_paths
) {
    auto *res = static_cast<PahoeSlangOutput *>(std::calloc(1, sizeof(PahoeSlangOutput)));
    if (!res) return nullptr;

    std::lock_guard<std::mutex> lock(g_slang_mutex);
    std::string diag_str;

    slang::IGlobalSession *global = get_global_session();
    if (!global) {
        res->diagnostics = dup_cstr("Failed to create Slang global session");
        return res;
    }

    slang::TargetDesc target = {};
    target.format = SLANG_SPIRV;
    target.profile = global->findProfile("glsl_450");

    slang::CompilerOptionEntry opts[3] = {};
    opts[0].name = slang::CompilerOptionName::EmitSpirvDirectly;
    opts[0].value.kind = slang::CompilerOptionValueKind::Int;
    opts[0].value.intValue0 = 1;

    opts[1].name = slang::CompilerOptionName::VulkanUseEntryPointName;
    opts[1].value.kind = slang::CompilerOptionValueKind::Int;
    opts[1].value.intValue0 = 1;

    opts[2].name = slang::CompilerOptionName::Optimization;
    opts[2].value.kind = slang::CompilerOptionValueKind::Int;
    opts[2].value.intValue0 = SLANG_OPTIMIZATION_LEVEL_NONE;

    slang::SessionDesc sdesc = {};
    sdesc.targets = &target;
    sdesc.targetCount = 1;
    sdesc.searchPaths = search_paths;
    sdesc.searchPathCount = static_cast<SlangInt>(num_search_paths);
    sdesc.compilerOptionEntries = opts;
    sdesc.compilerOptionEntryCount = 3;

    Slang::ComPtr<slang::ISession> session;
    if (SLANG_FAILED(global->createSession(sdesc, session.writeRef()))) {
        res->diagnostics = dup_cstr("Failed to create Slang session");
        return res;
    }

    Slang::ComPtr<slang::IBlob> diag;
    const char *mname = (module_name && module_name[0]) ? module_name : "live_shader";
    std::string vpath = std::string(mname) + ".slang";
    slang::IModule *module = session->loadModuleFromSourceString(
        mname, vpath.c_str(), source_code ? source_code : "", diag.writeRef()
    );
    append_diag(diag_str, diag.get());
    if (!module) {
        res->diagnostics = dup_cstr(diag_str.empty() ? "Slang loadModuleFromSourceString failed" : diag_str);
        return res;
    }

    const char *ename = (entry_name && entry_name[0]) ? entry_name : "main";
    Slang::ComPtr<slang::IEntryPoint> ep;
    if (SLANG_FAILED(module->findEntryPointByName(ename, ep.writeRef())) || !ep) {
        std::string avail;
        SlangInt32 ep_count = module->getDefinedEntryPointCount();
        for (SlangInt32 i = 0; i < ep_count; ++i) {
            Slang::ComPtr<slang::IEntryPoint> cand;
            if (SLANG_SUCCEEDED(module->getDefinedEntryPoint(i, cand.writeRef())) && cand) {
                if (!avail.empty()) avail += ", ";
                const char *cname = cand->getFunctionReflection() ? cand->getFunctionReflection()->getName() : "?";
                avail += cname ? cname : "?";
            }
        }
        std::string msg = diag_str;
        if (!msg.empty()) msg += "\n";
        msg += "Entry point not found: '" + std::string(ename) + "'";
        msg += avail.empty()
            ? " (module defines no [shader(\"compute\")] entry points)"
            : (" (available entry points: [" + avail + "])");
        res->diagnostics = dup_cstr(msg);
        return res;
    }

    slang::IComponentType *comps[2] = {module, ep.get()};
    Slang::ComPtr<slang::IComponentType> program;
    diag = nullptr;
    if (SLANG_FAILED(session->createCompositeComponentType(comps, 2, program.writeRef(), diag.writeRef()))) {
        append_diag(diag_str, diag.get());
        res->diagnostics = dup_cstr(diag_str);
        return res;
    }
    append_diag(diag_str, diag.get());

    Slang::ComPtr<slang::IComponentType> linked;
    diag = nullptr;
    if (SLANG_FAILED(program->link(linked.writeRef(), diag.writeRef()))) {
        append_diag(diag_str, diag.get());
        res->diagnostics = dup_cstr(diag_str);
        return res;
    }
    append_diag(diag_str, diag.get());

    Slang::ComPtr<slang::IBlob> code;
    diag = nullptr;
    if (SLANG_FAILED(linked->getEntryPointCode(0, 0, code.writeRef(), diag.writeRef())) || !code) {
        append_diag(diag_str, diag.get());
        res->diagnostics = dup_cstr(diag_str.empty() ? "Failed to emit SPIR-V" : diag_str);
        return res;
    }
    append_diag(diag_str, diag.get());

    std::string refl = reflect_to_json(linked->getLayout(), ename);

    res->spv_size = code->getBufferSize();
    if (res->spv_size > 0) {
        res->spv_bytes = static_cast<uint8_t *>(std::malloc(res->spv_size));
        if (!res->spv_bytes) {
            res->spv_size = 0;
            res->diagnostics = dup_cstr("Out of host memory allocating SPIR-V buffer");
            return res;
        }
        std::memcpy(res->spv_bytes, code->getBufferPointer(), res->spv_size);
    }
    res->reflection_json = dup_cstr(refl);
    res->diagnostics = dup_cstr(diag_str);
    res->ok = 1;
    return res;
}

extern "C" void pahoe_slang_free_output(PahoeSlangOutput *out) {
    if (!out) return;
    std::free(out->spv_bytes);
    std::free(out->reflection_json);
    std::free(out->diagnostics);
    std::free(out);
}
