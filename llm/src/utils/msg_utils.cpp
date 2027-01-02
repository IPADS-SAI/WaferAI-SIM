#include "utils/msg_utils.h"
#include "defs/global.h"
#include "defs/spec.h"

// Routers pack and unpack messages all the time, so the fields are written to and read
// from 32-bit words instead of going through sc_bv bit ranges.
namespace {
class BitWriter {
public:
    void put(uint32_t value, int bits) {
        uint64_t field = bits < 32 ? value & ((1u << bits) - 1) : value;
        field <<= pos % 32;
        words[pos / 32] |= (uint32_t)field;
        if (pos % 32 + bits > 32)
            words[pos / 32 + 1] |= (uint32_t)(field >> 32);
        pos += bits;
    }
    uint32_t words[8] = {};

private:
    int pos = 0;
};

class BitReader {
public:
    explicit BitReader(const sc_bv<256> &b) {
        for (int i = 0; i < 8; i++)
            words[i] = b.get_word(i);
    }
    uint32_t get(int bits) {
        uint64_t field = words[pos / 32];
        if (pos % 32 + bits > 32)
            field |= (uint64_t)words[pos / 32 + 1] << 32;
        field >>= pos % 32;
        pos += bits;
        return bits < 32 ? (uint32_t)field & ((1u << bits) - 1)
                         : (uint32_t)field;
    }

private:
    uint32_t words[8];
    int pos = 0;
};
} // namespace

sc_bv<256> SerializeMsg(const Msg &msg) {
    BitWriter w;
    w.put(msg.is_end_, M_D_IS_END);
    w.put(int(msg.msg_type_), M_D_MSG_TYPE);
    w.put(msg.seq_id_, M_D_SEQ_ID);
    w.put(msg.des_, M_D_DES);
    w.put(msg.offset_, M_D_OFFSET);
    w.put(msg.tag_id_, M_D_TAG_ID);
    w.put(msg.source_, M_D_SOURCE);
    w.put(msg.length_, M_D_LENGTH);
    w.put(msg.refill_, M_D_REFILL);
    w.put(msg.roofline_packets_, M_D_ROOFLINE);
    w.put(msg.config_end_, M_D_CONF_END);
    for (int i = 0; i < M_D_DATA / 32; i++)
        w.put(msg.data_.get_word(i), 32);

    sc_bv<256> out;
    for (int i = 0; i < 8; i++)
        out.set_word(i, w.words[i]);
    return out;
}

Msg DeserializeMsg(const sc_bv<256> &buffer) {
    BitReader r(buffer);
    Msg msg;
    msg.is_end_ = r.get(M_D_IS_END);
    msg.msg_type_ = MSG_TYPE(r.get(M_D_MSG_TYPE));
    msg.seq_id_ = r.get(M_D_SEQ_ID);
    msg.des_ = r.get(M_D_DES);
    msg.offset_ = r.get(M_D_OFFSET);
    msg.tag_id_ = r.get(M_D_TAG_ID);
    msg.source_ = r.get(M_D_SOURCE);
    msg.length_ = r.get(M_D_LENGTH);
    msg.refill_ = r.get(M_D_REFILL);
    msg.roofline_packets_ = r.get(M_D_ROOFLINE);
    msg.config_end_ = r.get(M_D_CONF_END);
    for (int i = 0; i < M_D_DATA / 32; i++)
        msg.data_.set_word(i, r.get(32));
    return msg;
}

void CalculatePacketNum(int output_size, int weight, int data_byte,
                        int &packet_num, int &end_length) {
    int slice_size = (output_size % weight) ? (output_size / weight + 1)
                                            : (output_size / weight);

    int slice_size_in_bit = slice_size * data_byte * 8;
    packet_num = (slice_size_in_bit % M_D_DATA)
                     ? (slice_size_in_bit / M_D_DATA + 1)
                     : (slice_size_in_bit / M_D_DATA);
    end_length = slice_size_in_bit - (packet_num - 1) * M_D_DATA;

    packet_num = packet_num % HW_NOC_PAYLOAD_PER_CYCLE
                     ? packet_num / HW_NOC_PAYLOAD_PER_CYCLE + 1
                     : packet_num / HW_NOC_PAYLOAD_PER_CYCLE;
}

bool IsBlockableMsgType(MSG_TYPE type) {
    switch (type) {
    case MSG_TYPE::DATA:
        return true;
    default:
        return false;
    }
}