#pragma once
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include <kamsta/datastructures/growt.hpp>

namespace kamsta {
enum class HashBackend : std::uint8_t {
    UnorderedMap,
    Growt,
};

template <
    HashBackend Backend,
    class Key,
    class T,
    class Hash      = std::hash<Key>,
    class KeyEqual  = std::equal_to<Key>,
    class Allocator = std::allocator<std::pair<Key const, T>>>
struct HashTableBackend;

template <class Key, class T, class Hash>
struct HashTableBackend<HashBackend::UnorderedMap, Key, T, Hash> {
    using type = std::unordered_map<Key, T, Hash>;
};
template <class Key, class T, class Hash>
struct HashTableBackend<HashBackend::Growt, Key, T, Hash> {
    using type = typename ::growt::table_config<
        Key,
        kamsta::growt::internal::Ensure64BitType<T>,
        kamsta::growt::DefaultHasherType,
        kamsta::growt::DefaultAllocatorType,
        hmod::neutral,
        hmod::ref_integrity>::table_type;
};

template <HashBackend Backend, class Key, class T, class Hash = std::hash<Key>>
class HashTableWrapper {
public:
    using table_type     = typename HashTableBackend<Backend, Key, T, Hash>::type;
    using iterator       = typename table_type::iterator;
    using const_iterator = typename table_type::const_iterator;
    using value_type     = typename table_type::value_type;

    HashTableWrapper() = default;

    template <class... Args>
    explicit HashTableWrapper(Args&&... args) : table_(std::forward<Args>(args)...) {}

    auto insert(value_type const& value) {
        return table_.insert(value);
    }
    auto insert(value_type&& value) {
        return table_.insert(std::move(value));
    }

    auto find(Key const& key) -> iterator {
        return table_.find(key);
    }
    auto find(Key const& key) const -> const_iterator {
        return table_.find(key);
    }

    auto get_underlying_table() -> table_type& {
        return table_;
    }
    auto get_underlying_table() const -> table_type const& {
        return table_;
    }

private:
    table_type table_;
};
template <class Key, class T, class Hash>
class HashTableWrapper<HashBackend::Growt, Key, T, Hash> {
public:
    using table_type = typename HashTableBackend<HashBackend::Growt, Key, T, Hash>::type;
    using value_type = std::pair<Key, T>;

    HashTableWrapper() = default;

    template <class... Args>
    explicit HashTableWrapper(Args&&... args) : table_(std::forward<Args>(args)...) {}

    auto insert(Key key, T value) {
        return table_.insert(encode_key(key), value);
    }

    auto find(Key key) {
        return table_.find(encode_key(key));
    }

    auto find(Key key) const {
        return table_.find(encode_key(key));
    }

    auto get_underlying_table() -> table_type& {
        return table_;
    }

    auto get_underlying_table() const -> table_type const& {
        return table_;
    }

private:
    static constexpr auto encode_key(Key v) -> Key {
        return static_cast<Key>(v + 1);
    }

    table_type table_;
};
} // namespace kamsta
