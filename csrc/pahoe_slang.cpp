/*
 * pahoe_slang.cpp — In-process Slang compiler + reflection bridge (libslang-compiler.so).
 *
 * Keeps a persistent slang::IGlobalSession alive so hot-reloading a shader in a
 * Jupyter notebook takes milliseconds without spawning slangc subprocesses.
 */
#include "pahoe_slang.h"

#include <slang-com-ptr.h>
#include <slang.h>

#include <cmath>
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

template <typename AttrOwner>
void append_user_attributes_json(std::ostringstream &os, AttrOwner *owner) {
    os << "[";
    if (!owner) {
        os << "]";
        return;
    }
    unsigned acount = owner->getUserAttributeCount();
    for (unsigned a = 0; a < acount; ++a) {
        auto *attr = owner->getUserAttributeByIndex(a);
        if (!attr) continue;
        if (a > 0) os << ",";
        const char *aname = attr->getName();
        os << "{\"name\":\"" << json_escape(aname ? aname : "") << "\",\"args\":[";
        uint32_t argc = attr->getArgumentCount();
        for (uint32_t k = 0; k < argc; ++k) {
            if (k > 0) os << ",";
            auto *at = attr->getArgumentType(k);
            if (at && at->getKind() == slang::TypeReflection::Kind::Scalar) {
                auto st = at->getScalarType();
                if (st == slang::TypeReflection::ScalarType::Float32 ||
                    st == slang::TypeReflection::ScalarType::Float64 ||
                    st == slang::TypeReflection::ScalarType::Float16) {
                    float fv = 0.0f;
                    if (SLANG_SUCCEEDED(attr->getArgumentValueFloat(k, &fv)) && std::isfinite(fv)) {
                        os << fv;
                    } else {
                        os << "0.0";
                    }
                } else {
                    int iv = 0;
                    if (SLANG_SUCCEEDED(attr->getArgumentValueInt(k, &iv))) {
                        os << iv;
                    } else {
                        os << "null";
                    }
                }
            } else {
                size_t slen = 0;
                const char *sv = attr->getArgumentValueString(k, &slen);
                if (sv != nullptr) {
                    os << "\"" << json_escape(std::string(sv, slen)) << "\"";
                } else {
                    float fv = 0.0f;
                    int iv = 0;
                    if (SLANG_SUCCEEDED(attr->getArgumentValueFloat(k, &fv)) && std::isfinite(fv)) {
                        os << fv;
                    } else if (SLANG_SUCCEEDED(attr->getArgumentValueInt(k, &iv))) {
                        os << iv;
                    } else {
                        os << "null";
                    }
                }
            }
        }
        os << "]}";
    }
    os << "]";
}

std::string resource_shape_name(unsigned shape) {
    unsigned base = shape & SLANG_RESOURCE_BASE_SHAPE_MASK;
    switch (base) {
        case SLANG_TEXTURE_1D: return "1d";
        case SLANG_TEXTURE_2D: return "2d";
        case SLANG_TEXTURE_3D: return "3d";
        case SLANG_TEXTURE_CUBE: return "cube";
        case SLANG_TEXTURE_BUFFER: return "texture_buffer";
        case SLANG_STRUCTURED_BUFFER: return "structured_buffer";
        case SLANG_BYTE_ADDRESS_BUFFER: return "byte_address_buffer";
        case SLANG_ACCELERATION_STRUCTURE: return "acceleration_structure";
        case SLANG_TEXTURE_SUBPASS: return "subpass";
        case SLANG_RESOURCE_NONE: return "none";
        default: return "other";
    }
}

std::string slang_result_base_name(slang::TypeReflection::ScalarType st) {
    using ST = slang::TypeReflection::ScalarType;
    switch (st) {
        case ST::Float32: return "float";
        case ST::Float64: return "double";
        case ST::Float16: return "half";
        case ST::Int32: return "int";
        case ST::UInt32: return "uint";
        case ST::Int64: return "int64_t";
        case ST::UInt64: return "uint64_t";
        case ST::Int16: return "int16_t";
        case ST::UInt16: return "uint16_t";
        case ST::Int8: return "int8_t";
        case ST::UInt8: return "uint8_t";
        case ST::Bool: return "bool";
        default: return "unknown";
    }
}

std::string result_type_name(
    slang::TypeReflection *t,
    int *out_channels,
    std::string *out_scalar
) {
    *out_channels = 0;
    *out_scalar = "unknown";
    if (!t) return "unknown";
    if (t->getKind() == slang::TypeReflection::Kind::Scalar) {
        *out_channels = 1;
        *out_scalar = scalar_type_name(t->getScalarType());
        return slang_result_base_name(t->getScalarType());
    }
    if (t->getKind() == slang::TypeReflection::Kind::Vector) {
        *out_channels = static_cast<int>(t->getElementCount());
        *out_scalar = scalar_type_name(t->getScalarType());
        std::string base = slang_result_base_name(t->getScalarType());
        return *out_channels > 1 ? base + std::to_string(*out_channels) : base;
    }
    const char *name = t->getName();
    return name ? name : "unknown";
}

std::string reflect_to_json(
    slang::ProgramLayout *layout,
    slang::IMetadata *metadata,
    const char *entry_name
) {
    std::ostringstream os;
    os << "{";

    // Entry point threadgroup size & user attributes
    SlangUInt tg[3] = {1, 1, 1};
    slang::FunctionReflection *ep_fn = nullptr;
    if (layout) {
        auto *ep = layout->findEntryPointByName(entry_name);
        if (!ep && layout->getEntryPointCount() > 0) {
            ep = layout->getEntryPointByIndex(0);
        }
        if (ep) {
            ep->getComputeThreadGroupSize(3, tg);
            ep_fn = ep->getFunction();
        }
    }
    os << "\"entry\":\"" << json_escape(entry_name ? entry_name : "main") << "\","
       << "\"threadgroup\":[" << tg[0] << "," << tg[1] << "," << tg[2] << "],"
       << "\"attributes\":";
    append_user_attributes_json(os, ep_fn);
    os << ",";

    struct BufInfo {
        std::string name;
        unsigned binding;
        unsigned set;
        bool writable;
        bool used;
        slang::VariableReflection *var;
    };
    struct PushField {
        std::string name;
        std::string dtype;
        unsigned count;
        size_t offset;
        size_t size;
        slang::VariableReflection *var;
    };
    struct ImageInfo {
        std::string name;
        unsigned binding;
        unsigned set;
        bool writable;
        bool used;
        bool combined;
        bool is_array;
        bool multisample;
        bool shadow;
        std::string shape;
        std::string result_type;
        std::string scalar;
        int channels;
        slang::VariableReflection *var;
    };
    struct SamplerInfo {
        std::string name;
        unsigned binding;
        unsigned set;
        bool used;
        slang::VariableReflection *var;
    };
    struct UnsupportedInfo {
        std::string name;
        unsigned binding;
        unsigned set;
        int type_kind;
        std::string shape;
        slang::VariableReflection *var;
    };

    std::vector<BufInfo> buffers;
    std::vector<ImageInfo> images;
    std::vector<SamplerInfo> samplers;
    std::vector<UnsupportedInfo> unsupported;
    std::vector<PushField> push_fields;
    size_t push_bytes = 0;
    bool push_used = false;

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
                    push_used = (push_bytes > 0);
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
                        pf.var = fld->getVariable();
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
                    // Slang's SPIR-V IMetadata currently returns false for PushConstantBuffer even
                    // when push fields are actively read (only descriptor-table bindings are tracked
                    // reliably in Slang 2026.x direct SPIR-V emit), so keep push_used conservative.
                    push_used = (push_bytes > 0);
                }
            } else if (
                cat == slang::ParameterCategory::DescriptorTableSlot ||
                cat == slang::ParameterCategory::ShaderResource ||
                cat == slang::ParameterCategory::UnorderedAccess ||
                cat == slang::ParameterCategory::SamplerState
            ) {
                std::string name = pname ? pname : ("res" + std::to_string(i));
                unsigned binding = param->getBindingIndex();
                unsigned set = param->getBindingSpace();
                bool used = true;
                if (metadata) {
                    bool u = true;
                    SlangResult rc = metadata->isParameterLocationUsed(
                        static_cast<SlangParameterCategory>(cat), set, binding, u
                    );
                    if (SLANG_FAILED(rc)) {
                        rc = metadata->isParameterLocationUsed(
                            SLANG_PARAMETER_CATEGORY_DESCRIPTOR_TABLE_SLOT, set, binding, u
                        );
                    }
                    if (SLANG_SUCCEEDED(rc)) {
                        used = u;
                    }
                }

                auto *t = tlayout->getType();
                auto tkind = t ? t->getKind() : slang::TypeReflection::Kind::None;
                unsigned shape = 0;
                unsigned access = 0;
                if (t && tkind == slang::TypeReflection::Kind::Resource) {
                    shape = t->getResourceShape();
                    access = t->getResourceAccess();
                }
                unsigned base_shape = shape & SLANG_RESOURCE_BASE_SHAPE_MASK;
                bool writable = (access == SLANG_RESOURCE_ACCESS_READ_WRITE || access == SLANG_RESOURCE_ACCESS_WRITE);

                if (tkind == slang::TypeReflection::Kind::SamplerState) {
                    SamplerInfo si;
                    si.name = name;
                    si.binding = binding;
                    si.set = set;
                    si.used = used;
                    si.var = param->getVariable();
                    samplers.push_back(si);
                } else if (
                    tkind == slang::TypeReflection::Kind::ShaderStorageBuffer ||
                    (tkind == slang::TypeReflection::Kind::Resource &&
                     (base_shape == SLANG_STRUCTURED_BUFFER || base_shape == SLANG_BYTE_ADDRESS_BUFFER))
                ) {
                    BufInfo bi;
                    bi.name = name;
                    bi.binding = binding;
                    bi.set = set;
                    bi.writable = writable;
                    bi.used = used;
                    bi.var = param->getVariable();
                    buffers.push_back(bi);
                } else if (
                    tkind == slang::TypeReflection::Kind::Resource &&
                    (base_shape == SLANG_TEXTURE_1D || base_shape == SLANG_TEXTURE_2D ||
                     base_shape == SLANG_TEXTURE_3D || base_shape == SLANG_TEXTURE_CUBE ||
                     base_shape == SLANG_TEXTURE_BUFFER || base_shape == SLANG_TEXTURE_SUBPASS)
                ) {
                    ImageInfo ii;
                    ii.name = name;
                    ii.binding = binding;
                    ii.set = set;
                    ii.writable = writable;
                    ii.used = used;
                    ii.combined = (shape & SLANG_TEXTURE_COMBINED_FLAG) != 0;
                    ii.is_array = (shape & SLANG_TEXTURE_ARRAY_FLAG) != 0;
                    ii.multisample = (shape & SLANG_TEXTURE_MULTISAMPLE_FLAG) != 0;
                    ii.shadow = (shape & SLANG_TEXTURE_SHADOW_FLAG) != 0;
                    ii.shape = resource_shape_name(shape);
                    auto *result_t = t->getResourceResultType();
                    if (!result_t) result_t = t->getElementType();
                    ii.result_type = result_type_name(result_t, &ii.channels, &ii.scalar);
                    ii.var = param->getVariable();
                    images.push_back(ii);
                } else {
                    UnsupportedInfo ui;
                    ui.name = name;
                    ui.binding = binding;
                    ui.set = set;
                    ui.type_kind = static_cast<int>(tkind);
                    ui.shape = shape != 0 ? resource_shape_name(shape) : "none";
                    ui.var = param->getVariable();
                    unsupported.push_back(ui);
                }
            }
        }
    }

    os << "\"buffers\":[";
    for (size_t i = 0; i < buffers.size(); ++i) {
        if (i) os << ",";
        os << "{\"name\":\"" << json_escape(buffers[i].name) << "\","
           << "\"binding\":" << buffers[i].binding << ","
           << "\"set\":" << buffers[i].set << ","
           << "\"writable\":" << (buffers[i].writable ? "true" : "false") << ","
           << "\"used\":" << (buffers[i].used ? "true" : "false") << ","
           << "\"attributes\":";
        append_user_attributes_json(os, buffers[i].var);
        os << "}";
    }
    os << "],\"images\":[";
    for (size_t i = 0; i < images.size(); ++i) {
        if (i) os << ",";
        os << "{\"name\":\"" << json_escape(images[i].name) << "\","
           << "\"binding\":" << images[i].binding << ","
           << "\"set\":" << images[i].set << ","
           << "\"writable\":" << (images[i].writable ? "true" : "false") << ","
           << "\"used\":" << (images[i].used ? "true" : "false") << ","
           << "\"combined\":" << (images[i].combined ? "true" : "false") << ","
           << "\"is_array\":" << (images[i].is_array ? "true" : "false") << ","
           << "\"multisample\":" << (images[i].multisample ? "true" : "false") << ","
           << "\"shadow\":" << (images[i].shadow ? "true" : "false") << ","
           << "\"shape\":\"" << json_escape(images[i].shape) << "\","
           << "\"result_type\":\"" << json_escape(images[i].result_type) << "\","
           << "\"scalar\":\"" << json_escape(images[i].scalar) << "\","
           << "\"channels\":" << images[i].channels << ","
           << "\"attributes\":";
        append_user_attributes_json(os, images[i].var);
        os << "}";
    }
    os << "],\"samplers\":[";
    for (size_t i = 0; i < samplers.size(); ++i) {
        if (i) os << ",";
        os << "{\"name\":\"" << json_escape(samplers[i].name) << "\","
           << "\"binding\":" << samplers[i].binding << ","
           << "\"set\":" << samplers[i].set << ","
           << "\"used\":" << (samplers[i].used ? "true" : "false") << ","
           << "\"attributes\":";
        append_user_attributes_json(os, samplers[i].var);
        os << "}";
    }
    os << "],\"unsupported\":[";
    for (size_t i = 0; i < unsupported.size(); ++i) {
        if (i) os << ",";
        os << "{\"name\":\"" << json_escape(unsupported[i].name) << "\","
           << "\"binding\":" << unsupported[i].binding << ","
           << "\"set\":" << unsupported[i].set << ","
           << "\"type_kind\":" << unsupported[i].type_kind << ","
           << "\"shape\":\"" << json_escape(unsupported[i].shape) << "\","
           << "\"attributes\":";
        append_user_attributes_json(os, unsupported[i].var);
        os << "}";
    }
    os << "],\"push_bytes\":" << push_bytes
       << ",\"push_used\":" << (push_used ? "true" : "false")
       << ",\"push_fields\":[";
    for (size_t i = 0; i < push_fields.size(); ++i) {
        if (i) os << ",";
        os << "{\"name\":\"" << json_escape(push_fields[i].name) << "\","
           << "\"dtype\":\"" << json_escape(push_fields[i].dtype) << "\","
           << "\"count\":" << push_fields[i].count << ","
           << "\"offset\":" << push_fields[i].offset << ","
           << "\"size\":" << push_fields[i].size << ","
           << "\"attributes\":";
        append_user_attributes_json(os, push_fields[i].var);
        os << "}";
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

extern "C" PahoeSlangOutput *pahoe_slang_compile_source_ex(
    const char *module_name,
    const char *source_code,
    const char *entry_name,
    const char *const *search_paths,
    uint32_t num_search_paths,
    const char *const *specialize_args,
    uint32_t num_specialize_args,
    int32_t opt_level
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

    int slang_opt = SLANG_OPTIMIZATION_LEVEL_NONE;
    if (opt_level == 1) slang_opt = SLANG_OPTIMIZATION_LEVEL_DEFAULT;
    else if (opt_level == 2) slang_opt = SLANG_OPTIMIZATION_LEVEL_HIGH;
    else if (opt_level >= 3) slang_opt = SLANG_OPTIMIZATION_LEVEL_MAXIMAL;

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
    opts[2].value.intValue0 = slang_opt;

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

    Slang::ComPtr<slang::IComponentType> to_link = program;
    if (specialize_args && num_specialize_args > 0) {
        std::vector<slang::SpecializationArg> spec_vec;
        spec_vec.reserve(num_specialize_args);
        auto *pre_layout = program->getLayout();
        for (uint32_t i = 0; i < num_specialize_args; ++i) {
            const char *arg_s = specialize_args[i] ? specialize_args[i] : "";
            slang::TypeReflection *ty = pre_layout ? pre_layout->findTypeByName(arg_s) : nullptr;
            if (ty != nullptr) {
                spec_vec.push_back(slang::SpecializationArg::fromType(ty));
            } else {
                spec_vec.push_back(slang::SpecializationArg::fromExpr(arg_s));
            }
        }
        Slang::ComPtr<slang::IComponentType> specialized;
        diag = nullptr;
        if (SLANG_FAILED(program->specialize(
                spec_vec.data(),
                static_cast<SlangInt>(spec_vec.size()),
                specialized.writeRef(),
                diag.writeRef()
            )) || !specialized) {
            append_diag(diag_str, diag.get());
            res->diagnostics = dup_cstr(diag_str.empty() ? "Slang specialize failed" : diag_str);
            return res;
        }
        append_diag(diag_str, diag.get());
        to_link = specialized;
    }

    Slang::ComPtr<slang::IComponentType> linked;
    diag = nullptr;
    if (SLANG_FAILED(to_link->link(linked.writeRef(), diag.writeRef()))) {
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

    Slang::ComPtr<slang::IMetadata> metadata;
    diag = nullptr;
    linked->getEntryPointMetadata(0, 0, metadata.writeRef(), diag.writeRef());

    std::string refl = reflect_to_json(linked->getLayout(), metadata.get(), ename);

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

extern "C" PahoeSlangOutput *pahoe_slang_compile_source(
    const char *module_name,
    const char *source_code,
    const char *entry_name,
    const char *const *search_paths,
    uint32_t num_search_paths
) {
    return pahoe_slang_compile_source_ex(
        module_name,
        source_code,
        entry_name,
        search_paths,
        num_search_paths,
        nullptr,
        0,
        SLANG_OPTIMIZATION_LEVEL_NONE
    );
}

extern "C" void pahoe_slang_free_output(PahoeSlangOutput *out) {
    if (!out) return;
    std::free(out->spv_bytes);
    std::free(out->reflection_json);
    std::free(out->diagnostics);
    std::free(out);
}
