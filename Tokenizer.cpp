#pragma once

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


int DICTIONARY_SIZE = 32000;
int SAVE_FREQUENCY = 100;

std::map<int, std::pair<int, int>> master;


arrow::Status readParquet(std::string filePath, std::shared_ptr<arrow::ChunkedArray>& column) {

    arrow::MemoryPool* pool = arrow::default_memory_pool();
    std::shared_ptr<arrow::io::RandomAccessFile> input;
    ARROW_ASSIGN_OR_RAISE(input, arrow::io::ReadableFile::Open(filePath))
    
    std::unique_ptr<parquet::arrow::FileReader> arrowReader;
    ARROW_ASSIGN_OR_RAISE(arrowReader, parquet::arrow::OpenFile(input, pool));

    std::shared_ptr<arrow::Table> table;
    ARROW_ASSIGN_OR_RAISE(table, arrowReader->ReadTable());

    column = table->GetColumnByName("text");

    return arrow::Status::OK();
}

bool processChunk(std::shared_ptr<arrow::Array> chunk, std::vector<int>& codedArray) {

    auto stringArray = std::static_pointer_cast<arrow::StringArray>(chunk);
    for (int64_t j = 0; j < stringArray->length(); ++j) {
        if (stringArray->IsValid(j)) {
            std::string_view row = stringArray->GetView(j);
            for (char character : row) {
                int byte = static_cast<int>(character);
                codedArray.push_back(byte);
            }
        } else {
            return false;
        }
    }
    return true;
}

void findPairs(std::unordered_map<size_t, int>& hashmap, std::vector<int>& codedArray) {

    for (int index = 0; index < codedArray.size() - 1; index++) {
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

void merge(std::vector<int>& codedArray, int a, int b, int tokenID) {

    std::vector<int> mergedArray;
    mergedArray.reserve(codedArray.size());
    for (int index = 0; index < codedArray.size() - 1; index++) {
        if (codedArray[index] == a && codedArray[index + 1] == b) {
            mergedArray.push_back(tokenID);
            index++;
        } else {
            mergedArray.push_back(codedArray[index]);
        }
    }
    codedArray = std::move(mergedArray);
}

std::string resolveToken(int tokenID) {

    if (tokenID <= 255) {
        if (tokenID == 32) {
            return "[space]";
        }
        return std::string(1, static_cast<char>(tokenID));
    }

    auto item = master.find(tokenID);
    if (item == master.end()) {
        return "ERROR: token does not exist";
    }

    std::pair<int, int> children = item->second;
    return resolveToken(children.first) + resolveToken(children.second); 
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

int main() {

    bool fastForward = false;

    loadJSON();
    if (!master.empty()) {
        if (master.size() == DICTIONARY_SIZE) {
            std::cout << "Training already completed " << master.size() << "/" << DICTIONARY_SIZE << std::endl;
            return 0;
        }
        std::cout << "Previous training data found " << master.size() << "/" << DICTIONARY_SIZE << std::endl;
        fastForward = true;
    }

    std::shared_ptr<arrow::ChunkedArray> contents;
    arrow::Status status = readParquet("corpus/train-00000-of-00002.parquet", contents);
    if (status.ok()) {
        int chunkCount = contents->num_chunks();
        int loadedChunks = 0;
        std::vector<int> codedArray; 
        std::cout << "Loading Chunk: " << (loadedChunks + 1) << "/" << (chunkCount + 1) << std::endl;
        for (int chunkIndex = 0; chunkIndex < chunkCount; ++chunkIndex) {
            std::shared_ptr<arrow::Array> chunk = contents->chunk(chunkIndex);
            bool chunkLoaded = processChunk(chunk, codedArray);
            
            if (!chunkLoaded) {
                std::cerr << "Error: could not load chunk #" << chunkIndex << std::endl; 
                return 2;
            }

            loadedChunks++;
            std::cout << "Loading Chunk: " << (loadedChunks + 1) << "/" << (chunkCount + 1) << std::endl;
        }

        int pass = 0;
        if (fastForward) {
            pass = static_cast<int>(master.size());
            for (int tokenID = 256; tokenID < 256 + pass; tokenID++) {
                auto it = master.find(tokenID);
                if (it != master.end()) {
                    merge(codedArray, it->second.first, it->second.second, tokenID);
                }
            }
            std::cout << "Training data loaded, continuing on pass " << pass << "/" << DICTIONARY_SIZE << std::endl;
        } else {
            std::cout << "Beginning to fill Dictionary with " << DICTIONARY_SIZE << " entries" << std::endl;
        }

        std::unordered_map<size_t, int> hashmap;
        for (; pass < DICTIONARY_SIZE; pass++) {
            findPairs(hashmap, codedArray);

            size_t highestHash = findMaximum(hashmap);
            std::pair<int, int> highestPair = extractPairFromHash(highestHash);
            
            int tokenID = 256 + pass;
            master[tokenID] = {highestPair.first, highestPair.second};
            merge(codedArray, highestPair.first, highestPair.second, tokenID);
            std::cout << "Completed Pass " << (pass + 1) << "/" << DICTIONARY_SIZE << ": " << resolveToken(tokenID) << std::endl;
            
            hashmap.clear();

            if (pass % SAVE_FREQUENCY == 0) {
                exportJSON();
            }
        }

        return 0;
    } else {
        std::cerr << "Error: " << status.ToString() << std::endl;
        return 1;
    }
}