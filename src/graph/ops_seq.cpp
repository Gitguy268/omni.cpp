// Sequence operators and StringNormalizer.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cctype>

#include "exec.h"

namespace omni {
namespace graph {

namespace {

Tensor make_sequence(std::vector<Tensor> items) {
    Tensor t;
    t.dtype = SEQUENCE;
    t.seq   = std::make_shared<std::vector<Tensor>>(std::move(items));
    return t;
}

const std::vector<Tensor> & items(const Tensor & t, const char * op) {
    if (!t.is_sequence() || !t.seq) fail(OMNI_ERR_RUN, std::string(op) + ": expected a sequence");
    return *t.seq;
}

int64_t position(Ctx & c, size_t input, int64_t size, int64_t def, bool insert) {
    int64_t p = c.has(input) ? at<int64_t>(c.input(input), 0) : def;
    if (p < 0) p += size;
    if (p < 0 || p > size || (!insert && p == size)) fail(OMNI_ERR_RUN, c.node.op + ": position out of range");
    return p;
}

void split_to_sequence(Ctx & c) {
    const Tensor & x = c.input(0);
    const int64_t axis = norm_axis(c.attr_i("axis", 0), x.rank(), "SplitToSequence");
    const int64_t len = x.shape[axis];
    std::vector<int64_t> sizes;
    bool drop_axis = false;
    if (!c.has(1)) {
        sizes.assign(size_t(len), 1);
        drop_axis = c.attr_i("keepdims", 1) == 0;
    } else if (c.input(1).rank() == 0) {
        const int64_t each = at<int64_t>(c.input(1), 0);
        if (each <= 0) fail(OMNI_ERR_RUN, "SplitToSequence: bad split");
        for (int64_t done = 0; done < len; done += each) sizes.push_back(std::min(each, len - done));
    } else {
        sizes = to_vector<int64_t>(c.input(1));
    }
    int64_t total = 0;
    for (int64_t s : sizes) {
        if (s < 0) fail(OMNI_ERR_RUN, "SplitToSequence: negative split");
        total += s;
    }
    if (total != len) fail(OMNI_ERR_RUN, "SplitToSequence: sizes do not add up");
    const int64_t outer = product(x.shape, 0, size_t(axis)), inner = product(x.shape, size_t(axis) + 1, x.rank());
    std::vector<Tensor> out;
    int64_t start = 0;
    for (int64_t s : sizes) {
        std::vector<int64_t> shape = x.shape;
        shape[axis] = s;
        Tensor part = Tensor::make(x.dtype, shape);
        for (int64_t o = 0; o < outer; o++) copy_elements(part, o * s * inner, x, (o * len + start) * inner, s * inner);
        if (drop_axis) {
            shape.erase(shape.begin() + axis);
            part = part.reshaped(shape);
        }
        out.push_back(std::move(part));
        start += s;
    }
    c.output(0, make_sequence(std::move(out)));
}

void concat_from_sequence(Ctx & c) {
    const auto & list = items(c.input(0), "ConcatFromSequence");
    if (list.empty()) fail(OMNI_ERR_RUN, "ConcatFromSequence: empty sequence");
    const bool new_axis = c.attr_i("new_axis", 0) != 0;
    const int64_t axis = norm_axis(c.attr_i("axis", 0), list[0].rank(), "ConcatFromSequence", new_axis ? 1 : 0);
    std::vector<Tensor> parts;
    for (const Tensor & t : list) {
        if (new_axis) {
            std::vector<int64_t> s = t.shape;
            s.insert(s.begin() + axis, 1);
            parts.push_back(t.reshaped(s));
        } else {
            parts.push_back(t);
        }
    }
    std::vector<const Tensor *> ptrs;
    for (const Tensor & t : parts) ptrs.push_back(&t);
    c.output(0, concat_tensors(ptrs, axis));
}

void string_normalizer(Ctx & c) {
    const Tensor & x = c.input(0);
    if (x.dtype != STRING || x.rank() < 1 || x.rank() > 2 || (x.rank() == 2 && x.shape[0] != 1)) {
        fail(OMNI_ERR_RUN, "StringNormalizer: needs strings of shape [C] or [1, C]");
    }
    const std::string action = c.attr_s("case_change_action", "NONE");
    const bool sensitive = c.attr_i("is_case_sensitive", 0) != 0;
    std::vector<std::string> stop;
    if (const Attr * a = c.attr("stopwords")) stop = a->strings;
    auto lower = [](std::string s) {
        for (char & ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    std::vector<std::string> out;
    for (const std::string & s : *x.strs) {
        bool drop = false;
        for (const std::string & w : stop) drop |= sensitive ? s == w : lower(s) == lower(w);
        if (drop) continue;
        std::string v = s;
        for (char & ch : v) {
            if (action == "LOWER") ch = char(std::tolower(static_cast<unsigned char>(ch)));
            if (action == "UPPER") ch = char(std::toupper(static_cast<unsigned char>(ch)));
        }
        out.push_back(v);
    }
    if (out.empty()) out.push_back("");
    std::vector<int64_t> shape = {int64_t(out.size())};
    if (x.rank() == 2) shape.insert(shape.begin(), 1);
    Tensor y = Tensor::make(STRING, shape);
    *y.strs = out;
    c.output(0, std::move(y));
}

} // namespace

void register_seq_ops(Registry & r) {
    r[":SequenceConstruct"] = [](Ctx & c) {
        std::vector<Tensor> list;
        for (size_t i = 0; i < c.in.size(); i++) list.push_back(c.input(i));
        c.output(0, make_sequence(std::move(list)));
    };
    r[":SequenceEmpty"] = [](Ctx & c) { c.output(0, make_sequence({})); };
    r[":SequenceAt"] = [](Ctx & c) {
        const auto & list = items(c.input(0), "SequenceAt");
        c.output(0, list[size_t(position(c, 1, int64_t(list.size()), 0, false))]);
    };
    r[":SequenceLength"] = [](Ctx & c) {
        c.output(0, from_vector<int64_t>({int64_t(items(c.input(0), "SequenceLength").size())}, {}));
    };
    r[":SequenceInsert"] = [](Ctx & c) {
        std::vector<Tensor> list = items(c.input(0), "SequenceInsert");
        const int64_t p = position(c, 2, int64_t(list.size()), int64_t(list.size()), true);
        list.insert(list.begin() + p, c.input(1));
        c.output(0, make_sequence(std::move(list)));
    };
    r[":SequenceErase"] = [](Ctx & c) {
        std::vector<Tensor> list = items(c.input(0), "SequenceErase");
        const int64_t p = position(c, 1, int64_t(list.size()), int64_t(list.size()) - 1, false);
        list.erase(list.begin() + p);
        c.output(0, make_sequence(std::move(list)));
    };
    r[":SplitToSequence"] = split_to_sequence;
    r[":ConcatFromSequence"] = concat_from_sequence;
    r[":StringNormalizer"] = string_normalizer;
}

} // namespace graph
} // namespace omni
