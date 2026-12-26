#include "arrow/api.h"
#include "arrow/io/api.h"
#include "parquet/arrow/reader.h"
#include "util.h"
#include <vector>
#include <string>
#include <string_view>
#include <iostream>
#include <fstream>
#include <unordered_map>
#include <cstdio>


int DICTIONARY_SIZE = 32000;
int SAVE_FREQUENCY = 100;

std::map<int, std::pair<int, int>> master;
std::unordered_map<size_t, int> mergeRanks;

const int SPECIAL_TOKEN_START = DICTIONARY_SIZE + 256;
const std::unordered_map<std::string, int> specialTokens = {
    {"<|endoftext|>", SPECIAL_TOKEN_START + 0},
    {"<|system|>",    SPECIAL_TOKEN_START + 1},
    {"<|user|>",      SPECIAL_TOKEN_START + 2},
    {"<|assistant|>", SPECIAL_TOKEN_START + 3},
    {"<|end|>",       SPECIAL_TOKEN_START + 4}
};
int SPECIAL_TOKEN_COUNT = specialTokens.size();

bool isSpecialToken(int id) {
    return id >= DICTIONARY_SIZE + 256;
}

arrow::Status readParquet(std::string filePath, std::shared_ptr<arrow::ChunkedArray>& column) {

    arrow::MemoryPool* pool = arrow::default_memory_pool();
    std::shared_ptr<arrow::io::RandomAccessFile> input;
    ARROW_ASSIGN_OR_RAISE(input, arrow::io::ReadableFile::Open(filePath));
    
    std::unique_ptr<parquet::arrow::FileReader> arrowReader;
    ARROW_ASSIGN_OR_RAISE(arrowReader, parquet::arrow::OpenFile(input, pool));

    std::shared_ptr<arrow::Table> table;
    ARROW_ASSIGN_OR_RAISE(table, arrowReader->ReadTable());

    column = table->GetColumnByName("text");

    return arrow::Status::OK();
}

std::vector<int> encodeChunk(std::string_view text);

bool processChunk(std::shared_ptr<arrow::Array> chunk, std::vector<int>& codedArray, bool useFastForward) {
    auto stringArray = std::static_pointer_cast<arrow::StringArray>(chunk);
    for (int64_t j = 0; j < stringArray->length(); ++j) {
        if (!stringArray->IsValid(j)) return false;

        std::string_view row = stringArray->GetView(j);
        if (useFastForward) {
            std::vector<int> rowTokens = encodeChunk(row);
            codedArray.insert(codedArray.end(), rowTokens.begin(), rowTokens.end());
        } else {
            for (char character : row) {
                codedArray.push_back(static_cast<unsigned char>(character));
            }
        }
        codedArray.push_back(SPECIAL_TOKEN_START);
    }
    return true;
}

void findPairs(std::unordered_map<size_t, int>& hashmap, std::vector<int>& codedArray) {

    for (int index = 0; index < codedArray.size() - 1; index++) {
        if (isSpecialToken(codedArray[index]) || isSpecialToken(codedArray[index + 1])) {
            continue;
        }
        size_t hash = generateHash(codedArray.at(index), codedArray.at(index + 1));
        if (hashmap.contains(hash)) {
            hashmap.at(hash) = hashmap.at(hash) + 1;
        } else {
            hashmap.insert({hash, 1});
        }
    }
}

size_t findMaximum(std::unordered_map<size_t, int>& hashmap) {

    int highest = -1;
    size_t highestHash;
    for (auto it = hashmap.begin(); it != hashmap.end(); it++) {
        if (it->second > highest) {
            highest = it->second;
            highestHash = it->first;
        } else if (it->second == highest) {
            std::pair<int, int> incumbentPair = extractPairFromHash(highestHash);
            std::pair<int, int> challengerPair = extractPairFromHash(it->first);
            if (incumbentPair.first > challengerPair.first) {
                highest = it->second;
                highestHash = it->first;
            } else if (incumbentPair.first == challengerPair.first) {
                if (incumbentPair.second > challengerPair.second) {
                    highest = it->second;
                    highestHash = it->first;
                }
            }
        }
    }
    return highestHash;
}

void merge(std::vector<int>& codedArray, std::unordered_map<size_t, int>& hashmap, int a, int b, int tokenID) {
    if (codedArray.size() < 2) return;

    auto inc = [&](int x, int y) {
        if (isSpecialToken(x) || isSpecialToken(y)) return;
        hashmap[generateHash(x, y)]++;
    };

    auto dec = [&](int x, int y) {
        if (isSpecialToken(x) || isSpecialToken(y)) return;
        auto it = hashmap.find(generateHash(x, y));
        if (it != hashmap.end()) {
            if (--it->second <= 0) {
                hashmap.erase(it);
            }
        }
    };

    std::vector<int> mergedArray;
    mergedArray.reserve(codedArray.size());
    bool prevWasMerged = false;

    for (size_t i = 0; i < codedArray.size(); ++i) {
        if (i + 1 < codedArray.size() && codedArray[i] == a && codedArray[i + 1] == b) {
            dec(a, b);
            if (!mergedArray.empty()) {
                if (!prevWasMerged) {
                    dec(codedArray[i - 1], a);
                }
                inc(mergedArray.back(), tokenID);
            }

            if (i + 2 < codedArray.size()) {
                dec(b, codedArray[i + 2]);
            }
            mergedArray.push_back(tokenID);
            prevWasMerged = true;
            ++i;
        } else {
            if (prevWasMerged) {
                inc(mergedArray.back(), codedArray[i]);
            }
            mergedArray.push_back(codedArray[i]);
            prevWasMerged = false;
        }
    }
    codedArray = std::move(mergedArray);
}

void merge(std::vector<int>& codedArray, int a, int b, int tokenID) {
    if (codedArray.size() < 2) return;

    size_t write = 0;
    for (size_t read = 0; read < codedArray.size(); ++read) {
        if (read + 1 < codedArray.size() && codedArray[read] == a && codedArray[read + 1] == b) {
            codedArray[write++] = tokenID;
            ++read;
        } else {
            codedArray[write++] = codedArray[read];
        }
    }
    codedArray.resize(write); // O(1) shrink, keeps allocated buffer
}

std::string resolveToken(int tokenID, bool prettyPrint) {

    if (tokenID <= 255) {
        if (tokenID == 32 && prettyPrint) {
            return "[space]";
        }
        return std::string(1, static_cast<char>(tokenID));
    }

    auto item = master.find(tokenID);
    if (item == master.end()) {
        return "ERROR: token does not exist";
    }

    std::pair<int, int> children = item->second;
    return resolveToken(children.first, prettyPrint) + resolveToken(children.second, prettyPrint); 
}

void exportJSON() {

    std::ofstream file("output.json");
    if (!file.is_open()) {
        std::cerr << "Could not write to file." << std::endl;
        return;
    }

    file << "{\n";
    bool first = true;
    
    for (const auto& [tokenID, pair] : master) {
        if (!first) {
            file << ",\n";
        }
        file << "  \"" << tokenID << "\": [\"" << pair.first << "\", \"" << pair.second << "\"]";
        first = false;
    }
    
    file << "\n}\n";
    file.close();
}

void loadJSON() {

    std::ifstream file("output.json");
    if (!file.is_open()) {
        std::cerr << "Failed to open file for reading.\n";
        return;
    }

    std::string line;
    
    while (std::getline(file, line)) {
        size_t colon = line.find(':');
        
        if (colon == std::string::npos) continue; 
        
        size_t q1 = line.find('"');
        size_t q2 = line.find('"', q1 + 1);
        
        size_t q3 = line.find('"', colon);
        size_t q4 = line.find('"', q3 + 1);
        
        size_t q5 = line.find('"', q4 + 1);
        size_t q6 = line.find('"', q5 + 1);
        
        if (q1 != std::string::npos && q6 != std::string::npos) {
            int token_id = std::stoi(line.substr(q1 + 1, q2 - q1 - 1));
            int target_a = std::stoi(line.substr(q3 + 1, q4 - q3 - 1));
            int target_b = std::stoi(line.substr(q5 + 1, q6 - q5 - 1));
            
            master[token_id] = {target_a, target_b};
        }
    }
}

void saveCheckpoint(const std::vector<int>& codedArray, size_t passCount) {
    std::ofstream file("checkpoint.bin.tmp", std::ios::binary);
    if (!file.is_open()) return;

    size_t arraySize = codedArray.size();
    file.write(reinterpret_cast<const char*>(&passCount), sizeof(passCount));
    file.write(reinterpret_cast<const char*>(&arraySize), sizeof(arraySize));
    file.write(reinterpret_cast<const char*>(codedArray.data()), arraySize * sizeof(int));
    file.close();

    std::rename("checkpoint.bin.tmp", "checkpoint.bin");
}

bool loadCheckpoint(std::vector<int>& codedArray, size_t expectedPassCount) {
    std::ifstream file("checkpoint.bin", std::ios::binary);
    if (!file.is_open()) return false;

    size_t savedPassCount = 0;
    size_t arraySize = 0;
    file.read(reinterpret_cast<char*>(&savedPassCount), sizeof(savedPassCount));
    file.read(reinterpret_cast<char*>(&arraySize), sizeof(arraySize));

    if (!file || savedPassCount != expectedPassCount) {
        return false;
    }

    codedArray.resize(arraySize);
    file.read(reinterpret_cast<char*>(codedArray.data()), arraySize * sizeof(int));
    return static_cast<bool>(file);
}

void buildMergeRanks() {
    mergeRanks.clear();
    mergeRanks.reserve(master.size());

    for (const auto& [tokenID, pair] : master) {
        size_t hash = generateHash(pair.first, pair.second);
        mergeRanks[hash] = tokenID;
    }
}

std::vector<int> encodeChunk(std::string_view text) {
    std::vector<int> tokens;
    tokens.reserve(text.size());

    for (char c : text) {
        tokens.push_back(static_cast<unsigned char>(c));
    }

    while (tokens.size() >= 2) {
        int bestTokenID = std::numeric_limits<int>::max();
        int bestA = -1;
        int bestB = -1;

        for (size_t i = 0; i < tokens.size() - 1; ++i) {
            size_t hash = generateHash(tokens[i], tokens[i + 1]);
            auto it = mergeRanks.find(hash);
            if (it != mergeRanks.end() && it->second < bestTokenID) {
                bestTokenID = it->second;
                bestA = tokens[i];
                bestB = tokens[i + 1];
            }
        }

        if (bestTokenID == std::numeric_limits<int>::max()) {
            break;
        }

        merge(tokens, bestA, bestB, bestTokenID);
    }

    return tokens;
}

std::vector<int> encode(std::string_view rawString) {
    std::vector<int> result;
    size_t pos = 0;

    while (pos < rawString.size()) {
        size_t earliestPos = std::string_view::npos;
        size_t matchedLen = 0;
        int matchedID = -1;

        for (const auto& [tag, id] : specialTokens) {
            size_t found = rawString.find(tag, pos);
            if (found != std::string_view::npos) {
                if (found < earliestPos || (found == earliestPos && tag.size() > matchedLen)) {
                    earliestPos = found;
                    matchedLen = tag.size();
                    matchedID = id;
                }
            }
        }

        if (earliestPos == std::string_view::npos) {
            std::vector<int> chunkTokens = encodeChunk(rawString.substr(pos));
            result.insert(result.end(), chunkTokens.begin(), chunkTokens.end());
            break;
        }

        if (earliestPos > pos) {
            std::vector<int> chunkTokens = encodeChunk(rawString.substr(pos, earliestPos - pos));
            result.insert(result.end(), chunkTokens.begin(), chunkTokens.end());
        }

        result.push_back(matchedID);
        pos = earliestPos + matchedLen;
    }

    return result;
}

std::string decode(std::vector<int>& codedArray) {
    std::string build = "";
    for (int token : codedArray) {
        if (token >= DICTIONARY_SIZE + 256 && token < DICTIONARY_SIZE + 256 + SPECIAL_TOKEN_COUNT) {
            continue;
        }
        build += resolveToken(token, false);
    }
    return build;
}

void writeFlatBinary(const std::string& filename, const std::vector<int>& tokens, size_t start, size_t end) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: could not open " << filename << " for writing.\n";
        return;
    }

    std::vector<uint16_t> buffer;
    buffer.reserve(end - start);

    for (size_t i = start; i < end; ++i) {
        if (tokens[i] < 0 || tokens[i] > UINT16_MAX) {
            std::cerr << "Error: token ID " << tokens[i] << " exceeds uint16_t range.\n";
            return;
        }
        buffer.push_back(static_cast<uint16_t>(tokens[i]));
    }

    file.write(reinterpret_cast<const char*>(buffer.data()), buffer.size() * sizeof(uint16_t));
    file.close();
}

void flatten(const std::vector<int>& codedArray, double trainRatio = 0.95) {
    if (codedArray.empty()) return;

    size_t splitIndex = static_cast<size_t>(codedArray.size() * trainRatio);

    writeFlatBinary("train.bin", codedArray, 0, splitIndex);
    writeFlatBinary("val.bin", codedArray, splitIndex, codedArray.size());

    std::cout << "Flattened dataset:\n"
              << "  train.bin: " << splitIndex << " tokens\n"
              << "  val.bin:   " << (codedArray.size() - splitIndex) << " tokens\n";
}

int main(int argc, char* argv[]) {
    if (argc == 2) {
        std::string arg = argv[1];
        if (argc == 2 && std::string(argv[1]) == "-encode") {
            loadJSON();
            buildMergeRanks();

            std::ostringstream ss;
            ss << std::cin.rdbuf();
            std::vector<int> ids = encode(ss.str());

            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) std::cout << ' ';
                std::cout << ids[i];
            }
            return 0;
        } else if (argc == 2 && std::string(argv[1]) == "-decode") {
            loadJSON();

            std::vector<int> ids;
            int id;
            while (std::cin >> id) {
                ids.push_back(id);
            }

            std::cout << decode(ids);
            return 0;
        } else if (arg == "-flatten" || arg == "-f") {
            loadJSON();
            if (master.size() < DICTIONARY_SIZE) {
                std::cout << "More training required" << master.size() << "/" << DICTIONARY_SIZE << std::endl;
                return 0;
            }
            std::vector<int> codedArray;
            int pass = master.size();
            bool checkpointLoaded = false;

            if (!master.empty()) {
                checkpointLoaded = loadCheckpoint(codedArray, pass);
                if (!checkpointLoaded) {
                    std::cerr << "Could not find a valid checkpoint file" << std::endl;
                    return 0;
                }  
            }

            std::cout << "Beginning flattening..." << std::endl;
            flatten(codedArray);
            std::cout << "Flattening completed successfully" << std::endl;
            return 0;
        } else if (arg == "-train" || arg == "-t") {
            loadJSON();
            if (master.size() >= DICTIONARY_SIZE) {
                std::cout << "Training already completed " << master.size() << "/" << DICTIONARY_SIZE << std::endl;
                return 0;
            }

            std::vector<int> codedArray;
            int pass = master.size();
            bool checkpointLoaded = false;

            if (!master.empty()) {
                std::cout << "Previous training data found " << pass << "/" << DICTIONARY_SIZE << std::endl;
                checkpointLoaded = loadCheckpoint(codedArray, pass);
                if (checkpointLoaded) {
                    std::cout << "Instant resume: loaded checkpoint.bin (" << codedArray.size() << " tokens)." << std::endl;
                }
            }

            if (!checkpointLoaded) {
                std::shared_ptr<arrow::ChunkedArray> contents;
                arrow::Status status = readParquet("corpus/train-00000-of-00002.parquet", contents);
                if (!status.ok()) {
                    std::cerr << "Error: " << status.ToString() << std::endl;
                    return 1;
                }

                buildMergeRanks();

                int chunkCount = contents->num_chunks();
                for (int chunkIndex = 0; chunkIndex < chunkCount; ++chunkIndex) {
                    std::cout << "Loading Chunk: " << (chunkIndex + 1) << "/" << chunkCount << std::endl;
                    if (!processChunk(contents->chunk(chunkIndex), codedArray, !master.empty())) {
                        std::cerr << "Error: could not load chunk #" << chunkIndex << std::endl;
                        return 2;
                    }
                }

                if (!master.empty()) {
                    saveCheckpoint(codedArray, pass);
                    std::cout << "Saved checkpoint.bin (" << codedArray.size()
                            << " tokens). Future startups will be instant." << std::endl;
                }
            }

            std::unordered_map<size_t, int> hashmap;
            findPairs(hashmap, codedArray);

            for (; pass < DICTIONARY_SIZE; ++pass) {
                size_t highestHash = findMaximum(hashmap);
                auto [a, b] = extractPairFromHash(highestHash);

                int tokenID = 256 + pass;
                master[tokenID] = {a, b};
                merge(codedArray, hashmap, a, b, tokenID);

                std::cout << "Completed Pass " << (pass + 1) << "/" << DICTIONARY_SIZE
                        << ": " << resolveToken(tokenID, true) << std::endl;

                if ((pass + 1) % SAVE_FREQUENCY == 0) {
                    exportJSON();
                    saveCheckpoint(codedArray, master.size());
                }
            }

            exportJSON();
            saveCheckpoint(codedArray, master.size());
            return 0;
        } else {
            std::cout << "Please enter a valid argument" << std::endl;
            return 0;
        }
    } else {
        std::cout << "Usage: ./build/tokenizer [-train | -flatten]" << std::endl;
        return 0;
    }
}